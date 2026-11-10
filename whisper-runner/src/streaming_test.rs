use std::collections::HashMap;
use std::time::{Duration, Instant};

use anyhow::{Result, anyhow};
use clap::Parser;
use command_utils::util::tracing::LoggingConfig;
use prost::Message;
use whisper_lib::whisper::streaming::audio_buffer::StreamingResampler;
use whisper_protobuf::protobuf::whisper::{Language, WhisperStreamingArg, WhisperStreamingResult};
use whisper_runner::audio::input::AudioNormalizedDecoder;

use symphonia::core::audio::Signal;

const WHISPER_SAMPLE_RATE: u32 = 16000;

#[derive(Parser, Debug)]
#[command(author, version, about = "Streaming Whisper integration test binary")]
struct Args {
    /// Input audio file path
    #[arg(long)]
    input: String,

    /// Language (e.g. "ja", "en"). Auto-detect if omitted.
    #[arg(long)]
    language: Option<String>,

    /// Chunk duration in seconds (supports fractional values like 0.2)
    #[arg(long, default_value_t = 1.0)]
    chunk_sec: f64,

    /// jobworkerp server address (e.g. "http://localhost:9000")
    #[arg(long)]
    server: Option<String>,

    /// Runner name on the server (default: "Whisper")
    #[arg(long, default_value = "Whisper")]
    runner_name: String,

    /// Channel name for the worker. If omitted, uses the default channel.
    #[arg(long)]
    channel: Option<String>,
}

fn vram_used() -> String {
    let pid = std::process::id().to_string();
    let out = std::process::Command::new("nvidia-smi")
        .args([
            "--query-compute-apps=pid,used_memory",
            "--format=csv,noheader,nounits",
        ])
        .output()
        .map(|o| String::from_utf8_lossy(&o.stdout).to_string())
        .unwrap_or_default();
    out.lines()
        .find(|l| l.starts_with(&format!("{pid},")))
        .map(|l| format!("{}MiB", l.split(", ").nth(1).unwrap_or("?")))
        .unwrap_or_else(|| "0MiB".into())
}

fn f32_to_i16_bytes(samples: &[f32]) -> Vec<u8> {
    samples
        .iter()
        .flat_map(|&s| {
            let clamped = s.clamp(-1.0, 1.0);
            let i16_val = (clamped * 32767.0) as i16;
            i16_val.to_le_bytes()
        })
        .collect()
}

fn parse_language(language: &Option<String>) -> i32 {
    language
        .as_ref()
        .and_then(|l| Language::from_str_name(&l.to_uppercase()))
        .map(|l| l as i32)
        .unwrap_or(Language::Auto as i32)
}

fn build_streaming_arg(pcm_bytes: Vec<u8>, lang: i32) -> WhisperStreamingArg {
    WhisperStreamingArg {
        pcm_data: pcm_bytes,
        sample_rate: Some(WHISPER_SAMPLE_RATE),
        channels: Some(1),
        bits_per_sample: Some(16),
        lang,
    }
}

/// Display a streaming result and accumulate confirmed text
fn display_result(
    result: &WhisperStreamingResult,
    confirmed_text: &mut String,
    infer_elapsed: Duration,
    total_start: &Instant,
) {
    for seg in &result.new_confirmed_segments {
        confirmed_text.push_str(&seg.text);
        eprintln!(
            "[CONFIRMED @ {:.2}s +{:.2}s] {}",
            seg.start, seg.duration, seg.text
        );
    }

    if !result.tentative_text.is_empty() {
        eprintln!("[TENTATIVE] {}", result.tentative_text);
    }

    eprintln!(
        "[CURRENT] {}{}",
        confirmed_text,
        if result.tentative_text.is_empty() {
            ""
        } else {
            &result.tentative_text
        }
    );

    tracing::debug!(
        "infer={:.3}s, offset={:.2}s, elapsed={:.3}s",
        infer_elapsed.as_secs_f64(),
        result.current_offset,
        total_start.elapsed().as_secs_f64(),
    );
}

fn print_stats(confirmed_text: &str, chunk_count: u64, total_elapsed: f64, audio_duration: f64) {
    eprintln!("\n--- Streaming Complete ---");
    eprintln!("Confirmed text: {}", confirmed_text);
    eprintln!("Chunks: {}", chunk_count);
    eprintln!("Total elapsed: {:.3}s", total_elapsed);
    if audio_duration > 0.0 {
        eprintln!("Audio duration: {:.3}s", audio_duration);
        eprintln!("RTF: {:.3}", total_elapsed / audio_duration);
    }
}

fn main() -> Result<()> {
    dotenvy::dotenv().ok();

    tokio::runtime::Runtime::new().unwrap().block_on(async {
        let log_filename = command_utils::util::tracing::create_filename_with_ip_postfix(
            "whisper_streaming_test",
            "log",
        );
        let conf = command_utils::util::tracing::load_tracing_config_from_env().unwrap_or_default();
        command_utils::util::tracing::tracing_init(LoggingConfig {
            file_name: Some(log_filename),
            ..conf
        })
        .await
    })?;

    let args = Args::parse();

    if args.server.is_some() {
        tokio::runtime::Runtime::new()
            .unwrap()
            .block_on(run_server_mode(&args))
    } else {
        run_local_mode(&args)
    }
}

// ---------------------------------------------------------------------------
// Local mode (existing logic)
// ---------------------------------------------------------------------------

fn run_local_mode(args: &Args) -> Result<()> {
    use jobworkerp_plugin_abi::OutputSink;
    use jobworkerp_plugin_abi::v2::{HighLevelSink, HighLevelSinkWithFinal, PluginV2};
    use whisper_runner::WhisperRunnerPlugin;

    eprintln!("--- Streaming Whisper Test (Local, V2 API) ---");
    eprintln!("Input: {}", args.input);
    eprintln!("Chunk: {}s", args.chunk_sec);

    // Drive the V2 plugin from a single tokio runtime owned by the test.
    let driver_rt = tokio::runtime::Runtime::new()?;
    driver_rt.block_on(async move {
        // 1. Initialize plugin from environment variables.
        let plugin =
            std::sync::Arc::new(tokio::sync::Mutex::new(WhisperRunnerPlugin::new_by_env()?));
        eprintln!("Plugin initialized.");
        let sessions: usize = std::env::var("REPRO_SESSIONS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(1);
        let max_chunks: u64 = std::env::var("REPRO_MAX_CHUNKS")
            .ok()
            .and_then(|v| v.parse().ok())
            .unwrap_or(u64::MAX);
        let recreate = std::env::var("REPRO_RECREATE").is_ok();
        let mut plugin = plugin;
        for session in 0..sessions {
            if recreate && session > 0 {
                drop(plugin);
                tokio::time::sleep(Duration::from_secs(2)).await;
                eprintln!("=== plugin dropped; vram={}", vram_used());
                plugin = std::sync::Arc::new(tokio::sync::Mutex::new(
                    WhisperRunnerPlugin::new_by_env()?,
                ));
            }
            eprintln!("=== session {session} start; vram={}", vram_used());

            // 2. Open audio file.
            let mut audio_dec = AudioNormalizedDecoder::new(args.input.clone(), args.chunk_sec, 0)?;

            // 3. Read first buffer to get spec.
            let first_buf = audio_dec
                .decode_buffered_fill_next(None)?
                .ok_or_else(|| anyhow!("empty audio file"))?;
            let source_rate = first_buf.spec().rate;
            let first_pcm: Vec<f32> = first_buf.chan(0).to_vec();

            let audio_duration = audio_dec
                .total_frames
                .map(|f| f as f64 / source_rate as f64)
                .unwrap_or(0.0);
            eprintln!(
                "Audio: rate={}Hz, duration={:.1}s",
                source_rate, audio_duration
            );

            // 4. Resample first chunk if needed.
            let mut resampler = if source_rate != WHISPER_SAMPLE_RATE {
                Some(StreamingResampler::new(source_rate, WHISPER_SAMPLE_RATE)?)
            } else {
                None
            };
            let first_resampled = if let Some(ref mut r) = resampler {
                r.process_chunk(&first_pcm)?
            } else {
                first_pcm
            };

            // 5. Setup V2 client-stream input sink. The plugin keeps the
            //    Receiver internally; we get the Sender wrapped in OutputSink.
            let in_sink = plugin
                .lock()
                .await
                .setup_client_stream_channel_v2(Some("run_streaming"))
                .await
                .ok_or_else(|| anyhow!("setup_client_stream_channel returned None"))?;
            let in_hl = HighLevelSinkWithFinal::from_ffi(in_sink);

            // 6. Setup V2 output sink: an mpsc channel whose receiver we own,
            //    wrapped into a HighLevelSink for the plugin's run_stream to
            //    push results into.
            let (out_tx, mut out_rx) = tokio::sync::mpsc::channel::<Vec<u8>>(32);
            let out_sink = HighLevelSink::from_ffi(OutputSink::from_sender(out_tx));

            // 7. Encode initial request and pass it via run_stream `args`
            //    (V2 contract: the initial request travels through `args`; the
            //    client-stream channel carries only subsequent feed chunks).
            let lang = parse_language(&args.language);
            let initial_arg = build_streaming_arg(f32_to_i16_bytes(&first_resampled), lang);
            let initial_buf = initial_arg.encode_to_vec();

            let plugin_c = plugin.clone();
            let run_handle = tokio::spawn(async move {
                plugin_c
                    .lock()
                    .await
                    .run_stream(
                        initial_buf,
                        HashMap::new(),
                        Some("run_streaming".to_string()),
                        out_sink,
                    )
                    .await
            });
            eprintln!("Stream started.");

            let total_start = Instant::now();
            let chunk_sec = args.chunk_sec;

            // 8. Feed task: stream remaining audio chunks into the plugin's input sink.
            let feed_handle = tokio::spawn(async move {
                let mut chunk_count: u64 = 1; // first chunk already sent
                loop {
                    let buf_opt = audio_dec.decode_buffered_fill_next(None);
                    match buf_opt {
                        Ok(Some(buf)) => {
                            let pcm: Vec<f32> = buf.chan(0).to_vec();
                            let resampled = if let Some(ref mut r) = resampler {
                                r.process_chunk(&pcm)?
                            } else {
                                pcm
                            };
                            let arg = build_streaming_arg(f32_to_i16_bytes(&resampled), lang);
                            if chunk_count >= max_chunks {
                                break;
                            }
                            if in_hl.send(arg.encode_to_vec(), false).await.is_err() {
                                eprintln!("Feed sink closed unexpectedly");
                                break;
                            }
                            chunk_count += 1;
                            tokio::time::sleep(Duration::from_secs_f64(chunk_sec)).await;
                        }
                        Ok(None) => {
                            if let Some(ref mut r) = resampler {
                                let flushed = r.flush(&[])?;
                                if !flushed.is_empty() {
                                    let arg = build_streaming_arg(f32_to_i16_bytes(&flushed), lang);
                                    let _ = in_hl.send(arg.encode_to_vec(), false).await;
                                }
                            }
                            break;
                        }
                        Err(e) => {
                            eprintln!("Audio decode error: {}", e);
                            break;
                        }
                    }
                }
                // Dropping `in_hl` here closes the input mpsc → plugin sees EOF
                // and finalizes (after flushing the resampler tail).
                drop(in_hl);
                Ok::<u64, anyhow::Error>(chunk_count)
            });

            // 9. Receive loop: drain output sink until EOF (sink dropped by run_stream).
            let mut confirmed_text = String::new();
            while let Some(data) = out_rx.recv().await {
                let infer_start = Instant::now();
                let result = WhisperStreamingResult::decode(data.as_slice())
                    .map_err(|e| anyhow!("decode streaming result error: {}", e))?;
                let infer_elapsed = infer_start.elapsed();
                display_result(&result, &mut confirmed_text, infer_elapsed, &total_start);
            }

            // 10. Await feed task and run_stream task, then show stats.
            let chunk_count = feed_handle
                .await
                .map_err(|e| anyhow!("feed task join: {}", e))??;
            let run_result = run_handle
                .await
                .map_err(|e| anyhow!("run_stream join: {}", e))?;
            if let Err(e) = run_result {
                eprintln!("run_stream returned error: {}", e);
            }

            let total_elapsed = total_start.elapsed().as_secs_f64();
            print_stats(&confirmed_text, chunk_count, total_elapsed, audio_duration);
            eprintln!("=== session {session} end; vram={}", vram_used());
        }
        Ok::<(), anyhow::Error>(())
    })
}

// ---------------------------------------------------------------------------
// Server mode (gRPC streaming via jobworkerp server)
// ---------------------------------------------------------------------------

/// Fixed worker name used for streaming test
const STREAMING_TEST_WORKER_NAME: &str = "WhisperStreamingTest";

/// Ensure a worker for streaming test exists on the server.
/// Deletes any existing worker with the same name first so that config changes
/// are always reflected.
async fn ensure_worker(
    client: &jobworkerp_client::client::JobworkerpClient,
    runner_name: &str,
    runner_settings: Vec<u8>,
    channel: Option<String>,
) -> Result<jobworkerp_client::jobworkerp::data::WorkerId> {
    use jobworkerp_client::command::to_request;
    use jobworkerp_client::jobworkerp::data::{QueueType, ResponseType, RetryPolicy, WorkerData};
    use jobworkerp_client::jobworkerp::service::{RunnerNameRequest, WorkerNameRequest};

    let metadata: HashMap<String, String> = HashMap::new();

    // 1. Resolve runner by name
    let runner_resp = client
        .runner_client()
        .await
        .find_by_name(to_request(
            &metadata,
            RunnerNameRequest {
                name: runner_name.to_string(),
            },
        )?)
        .await
        .map_err(|e| anyhow!("find runner '{}' failed: {}", runner_name, e))?;

    let runner = runner_resp
        .into_inner()
        .data
        .ok_or_else(|| anyhow!("Runner '{}' not found on server", runner_name))?;
    let runner_id = runner.id.ok_or_else(|| anyhow!("Runner has no id"))?;
    eprintln!("Found runner '{}': id={}", runner_name, runner_id.value);

    // 2. Check existing worker - reuse if config matches, otherwise recreate
    let worker_resp = client
        .worker_client()
        .await
        .find_by_name(to_request(
            &metadata,
            WorkerNameRequest {
                name: STREAMING_TEST_WORKER_NAME.to_string(),
            },
        )?)
        .await
        .map_err(|e| anyhow!("find worker failed: {}", e))?;

    if let Some(existing) = worker_resp.into_inner().data
        && let (Some(wid), Some(wdata)) = (existing.id.as_ref(), existing.data.as_ref())
    {
        // Reuse if runner_settings and channel match
        let config_matches = wdata.runner_settings == runner_settings
            && wdata.channel == channel
            && wdata.runner_id == Some(runner_id);
        if config_matches {
            eprintln!(
                "Reusing existing worker '{}' (id={})",
                STREAMING_TEST_WORKER_NAME, wid.value
            );
            return Ok(*wid);
        }
        eprintln!(
            "Config changed, deleting worker '{}' (id={})",
            STREAMING_TEST_WORKER_NAME, wid.value
        );
        client
            .worker_client()
            .await
            .delete(to_request(&metadata, *wid)?)
            .await
            .map_err(|e| anyhow!("delete worker failed: {}", e))?;
    }

    // 3. Create worker
    let worker_data = WorkerData {
        name: STREAMING_TEST_WORKER_NAME.to_string(),
        description: "Auto-created worker for streaming test".to_string(),
        runner_id: Some(runner_id),
        runner_settings,
        retry_policy: Some(RetryPolicy {
            r#type: 0, // NONE
            interval: 1000,
            max_interval: 1000,
            max_retry: 0,
            basis: 2.0,
        }),
        periodic_interval: 0,
        channel,
        queue_type: QueueType::Normal as i32,
        response_type: ResponseType::Direct as i32,
        store_success: false,
        store_failure: true,
        use_static: true, // Whisper model is heavy; pool runner instances
        broadcast_results: true,
    };

    let create_resp = client
        .worker_client()
        .await
        .create(to_request(&metadata, worker_data)?)
        .await
        .map_err(|e| anyhow!("create worker failed: {}", e))?;

    let worker_id = create_resp
        .into_inner()
        .id
        .ok_or_else(|| anyhow!("create worker returned no id"))?;

    eprintln!(
        "Created worker '{}': id={}",
        STREAMING_TEST_WORKER_NAME, worker_id.value
    );
    Ok(worker_id)
}

/// Build WhisperSetting from environment variables (mirrors local mode config).
fn build_whisper_setting_from_env() -> whisper_protobuf::protobuf::whisper::WhisperSetting {
    use whisper_protobuf::protobuf::whisper::WhisperSetting;
    use whisper_protobuf::protobuf::whisper::whisper_setting::Task;

    let task = match std::env::var("WHISPER_TASK").as_deref() {
        Ok("translate") => Task::Translate,
        _ => Task::Transcribe,
    };
    let timestamps = std::env::var("WHISPER_TIMESTAMPS")
        .map(|v| v == "true")
        .unwrap_or(false);
    let use_cpu = std::env::var("WHISPER_USE_CPU")
        .map(|v| v == "true")
        .unwrap_or(false);
    let quantized = std::env::var("WHISPER_QUANTIZED")
        .map(|v| v == "true")
        .unwrap_or(false);
    let model = std::env::var("WHISPER_MODEL").ok();

    WhisperSetting {
        model,
        use_cpu,
        quantized,
        task: task as i32,
        timestamps,
        streaming: None, // server-side streaming config comes from runner defaults
    }
}

async fn run_server_mode(args: &Args) -> Result<()> {
    use jobworkerp_client::client::JobworkerpClient;
    use jobworkerp_client::jobworkerp::data::result_output_item::Item;
    use jobworkerp_client::jobworkerp::data::{FeedDataTransport, JobId};
    use jobworkerp_client::jobworkerp::service::client_stream_request::Request;
    use jobworkerp_client::jobworkerp::service::job_request::Worker;
    use jobworkerp_client::jobworkerp::service::{ClientStreamRequest, JobRequest};

    let server_addr = args.server.as_ref().unwrap().clone();

    eprintln!("--- Streaming Whisper Test (Server: {}) ---", server_addr);
    eprintln!("Input: {}", args.input);
    eprintln!("Chunk: {}s", args.chunk_sec);
    eprintln!("Runner: {}", args.runner_name);
    eprintln!(
        "Channel: {}",
        args.channel.as_deref().unwrap_or("(default)")
    );

    // 1. Connect to server for worker setup (short timeout)
    let setup_client =
        JobworkerpClient::new(server_addr.clone(), Some(Duration::from_secs(30))).await?;
    eprintln!("Connected to server.");

    // 2. Ensure worker exists (delete + create)
    let setting = build_whisper_setting_from_env();
    let runner_settings = setting.encode_to_vec();
    let worker_id = ensure_worker(
        &setup_client,
        &args.runner_name,
        runner_settings,
        args.channel.clone(),
    )
    .await?;
    drop(setup_client);

    // 3. Open audio file and read first chunk
    let mut audio_dec = AudioNormalizedDecoder::new(args.input.clone(), args.chunk_sec, 0)?;

    let first_buf = audio_dec
        .decode_buffered_fill_next(None)?
        .ok_or_else(|| anyhow!("empty audio file"))?;
    let source_rate = first_buf.spec().rate;
    let first_pcm: Vec<f32> = first_buf.chan(0).to_vec();

    let audio_duration = audio_dec
        .total_frames
        .map(|f| f as f64 / source_rate as f64)
        .unwrap_or(0.0);
    eprintln!(
        "Audio: rate={}Hz, duration={:.1}s",
        source_rate, audio_duration
    );

    // Reconnect with endpoint timeout scaled to audio duration
    let endpoint_timeout = Duration::from_secs((audio_duration as u64) + 180);
    let client = JobworkerpClient::new(server_addr, Some(endpoint_timeout)).await?;

    let mut resampler = if source_rate != WHISPER_SAMPLE_RATE {
        Some(StreamingResampler::new(source_rate, WHISPER_SAMPLE_RATE)?)
    } else {
        None
    };

    let first_resampled = if let Some(ref mut r) = resampler {
        r.process_chunk(&first_pcm)?
    } else {
        first_pcm
    };

    // 4. Build initial streaming arg
    let lang = parse_language(&args.language);
    let initial_arg = build_streaming_arg(f32_to_i16_bytes(&first_resampled), lang);
    let initial_bytes = initial_arg.encode_to_vec();

    // 5. Build client stream: first message is job_request, then feed_data chunks
    let job_req = JobRequest {
        worker: Some(Worker::WorkerId(worker_id)),
        args: initial_bytes,
        using: Some("run_streaming".to_string()),
        timeout: Some(((audio_duration as u64) + 120) * 1000),
        ..Default::default()
    };

    let chunk_sec = args.chunk_sec;

    let (req_tx, req_rx) = tokio::sync::mpsc::channel::<ClientStreamRequest>(32);

    // 6. Feed task: send job_request first, then audio chunks via client stream
    let feed_handle = tokio::spawn(async move {
        // Send job_request as the first message on the stream
        if let Err(e) = req_tx
            .send(ClientStreamRequest {
                request: Some(Request::JobRequest(job_req)),
            })
            .await
        {
            tracing::warn!("Failed to send job_request: {}", e);
            return Ok::<u64, anyhow::Error>(0);
        }

        let mut chunk_count: u64 = 1; // first chunk sent as initial arg

        loop {
            let buf_opt = audio_dec.decode_buffered_fill_next(None);
            match buf_opt {
                Ok(Some(buf)) => {
                    let pcm: Vec<f32> = buf.chan(0).to_vec();
                    let resampled = if let Some(ref mut r) = resampler {
                        r.process_chunk(&pcm).map_err(|e| anyhow!("{}", e))?
                    } else {
                        pcm
                    };

                    let arg = build_streaming_arg(f32_to_i16_bytes(&resampled), lang);
                    let feed_msg = ClientStreamRequest {
                        request: Some(Request::FeedData(FeedDataTransport {
                            data: arg.encode_to_vec(),
                            is_final: false,
                        })),
                    };

                    if req_tx.send(feed_msg).await.is_err() {
                        eprintln!("Client stream channel closed unexpectedly");
                        break;
                    }
                    chunk_count += 1;

                    // Simulate real-time playback
                    tokio::time::sleep(Duration::from_secs_f64(chunk_sec)).await;
                }
                Ok(None) => {
                    // EOF: flush resampler
                    if let Some(ref mut r) = resampler {
                        let flushed = r.flush(&[]).map_err(|e| anyhow!("{}", e))?;
                        if !flushed.is_empty() {
                            let arg = build_streaming_arg(f32_to_i16_bytes(&flushed), lang);
                            if let Err(e) = req_tx
                                .send(ClientStreamRequest {
                                    request: Some(Request::FeedData(FeedDataTransport {
                                        data: arg.encode_to_vec(),
                                        is_final: false,
                                    })),
                                })
                                .await
                            {
                                tracing::warn!("Failed to send flush data: {}", e);
                            }
                        }
                    }

                    // Send final signal
                    if let Err(e) = req_tx
                        .send(ClientStreamRequest {
                            request: Some(Request::FeedData(FeedDataTransport {
                                data: vec![],
                                is_final: true,
                            })),
                        })
                        .await
                    {
                        tracing::warn!("Failed to send final signal: {}", e);
                    }

                    break;
                }
                Err(e) => {
                    eprintln!("Audio decode error: {}", e);
                    // Send final signal to close the stream cleanly
                    if let Err(send_err) = req_tx
                        .send(ClientStreamRequest {
                            request: Some(Request::FeedData(FeedDataTransport {
                                data: vec![],
                                is_final: true,
                            })),
                        })
                        .await
                    {
                        tracing::warn!("Failed to send final signal after error: {}", send_err);
                    }
                    break;
                }
            }
        }
        Ok::<u64, anyhow::Error>(chunk_count)
    });

    // 7. Open bidirectional stream
    // NOTE: The feed_handle task above may finish sending all chunks (including is_final)
    // before enqueue_with_client_stream is called. This is safe because the mpsc channel
    // buffers messages, so the receiver will consume them when it starts reading.
    let req_stream = tokio_stream::wrappers::ReceiverStream::new(req_rx);
    let response = client
        .job_client()
        .await
        .enqueue_with_client_stream(req_stream)
        .await
        .map_err(|e| anyhow!("enqueue_with_client_stream failed: {}", e))?;

    // Extract job_id from response metadata
    let meta_map = response.metadata().clone();
    let job_id = meta_map
        .get_bin("x-job-id-bin")
        .and_then(|v| v.to_bytes().ok())
        .and_then(|bytes| JobId::decode(bytes.as_ref()).ok());
    if let Some(ref jid) = job_id {
        eprintln!("Job enqueued: id={}", jid.value);
    } else {
        tracing::warn!("Could not extract job_id from response metadata");
    }

    let mut streaming = response.into_inner();

    let total_start = Instant::now();

    // 8. Receive loop
    let mut confirmed_text = String::new();
    let mut last_tentative_text = String::new();
    let mut received_final = false;

    while let Ok(Some(item)) = streaming.message().await {
        let infer_start = Instant::now();
        match &item.item {
            Some(Item::Data(data)) => {
                let result = WhisperStreamingResult::decode(data.as_slice())
                    .map_err(|e| anyhow!("decode streaming result error: {}", e))?;
                let infer_elapsed = infer_start.elapsed();

                last_tentative_text = result.tentative_text.clone();
                display_result(&result, &mut confirmed_text, infer_elapsed, &total_start);

                if result.is_final {
                    received_final = true;
                    last_tentative_text.clear();
                    break;
                }
            }
            Some(Item::End(_trailer)) => {
                eprintln!("[STREAM END]");
                break;
            }
            Some(Item::FinalCollected(data)) => {
                let result = WhisperStreamingResult::decode(data.as_slice())
                    .map_err(|e| anyhow!("decode final result error: {}", e))?;
                let infer_elapsed = infer_start.elapsed();
                display_result(&result, &mut confirmed_text, infer_elapsed, &total_start);
                received_final = true;
                last_tentative_text.clear();
                break;
            }
            None => {}
        }
    }

    // Append remaining tentative text if stream ended without is_final
    if !received_final && !last_tentative_text.is_empty() {
        eprintln!("[WARN] Stream ended without is_final; appending last tentative text");
        confirmed_text.push_str(&last_tentative_text);
    }

    // 9. Wait for feed task and show stats
    let chunk_count = feed_handle
        .await
        .map_err(|e| anyhow!("feed task panicked: {}", e))??;
    let total_elapsed = total_start.elapsed().as_secs_f64();

    print_stats(&confirmed_text, chunk_count, total_elapsed, audio_duration);

    Ok(())
}

extern crate prost_build;
fn main() {
    prost_build::Config::new()
        .protoc_arg("--experimental_allow_proto3_optional")
        .type_attribute(
            ".",
            "#[derive(serde::Serialize, serde::Deserialize, schemars::JsonSchema)]",
        )
        .compile_protos(
            &[
                "protobuf/whisper/language.proto",
                "protobuf/whisper/whisper_setting.proto",
                "protobuf/whisper/pcm_arg.proto",
                "protobuf/whisper/url_arg.proto",
                "protobuf/whisper/whisper_result.proto",
                "protobuf/whisper/streaming_arg.proto",
                "protobuf/whisper/streaming_result.proto",
            ],
            &["protobuf"],
        )
        .unwrap();
}

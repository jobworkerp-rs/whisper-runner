
pub mod protobuf {
    pub mod whisper {
        include!(concat!(env!("OUT_DIR"), "/whisper.rs"));
    }
}

//! From-scratch image codecs: PNG (decode/encode), baseline JPEG (decode),
//! BMP and PPM (decode/encode), plus the compression primitives they need.

pub mod bmp;
pub mod crc;
pub mod deflate;
pub mod inflate;
pub mod jpeg;
pub mod png;
pub mod ppm;

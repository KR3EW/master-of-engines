//! How fast records of the size a large model has are sealed, written, read and opened:
//! `shelf_speed DIR [PAGES]`. Uses DIR for its files and removes them.

use moe_engine::shelf::{Keep, Shelf, ShelfConfig};
use std::time::Instant;

fn main() {
    let mut args = std::env::args().skip(1);
    let dir = std::path::PathBuf::from(args.next().expect("directory"));
    let pages: usize = args.next().map_or(40, |n| n.parse().expect("pages"));
    let mut shelf = Shelf::open(ShelfConfig {
        dir: dir.clone(),
        keep: Keep::Run,
        max_bytes: 1 << 40,
        max_bytes_per_day: 1 << 50,
        keep_free: 0,
        page: 256,
        origin: String::new(),
    })
    .expect("shelf");
    // 256 tokens of 23040 bytes.
    let rows: Vec<u32> = (0..256 * 5760u32)
        .map(|i| i.wrapping_mul(2_654_435_761))
        .collect();
    let tokens: Vec<u32> = (0..256 * pages as u32).collect();
    let point = shelf.point(&tokens);
    let gb = (pages * rows.len() * 4) as f64 / 1e9;
    let t = Instant::now();
    for name in &point.pages {
        shelf.put_page(name, &rows).expect("put");
    }
    let put = t.elapsed().as_secs_f64();
    shelf.put_point(&point, &rows).expect("state");
    let t = Instant::now();
    for name in &point.pages {
        assert!(shelf.page(name).expect("get") == rows);
    }
    let get = t.elapsed().as_secs_f64();
    println!(
        "{pages} pages, {gb:.2} GB: put {:.2} GB/s, get {:.2} GB/s",
        gb / put,
        gb / get
    );
    drop(shelf);
    drop(Shelf::open(ShelfConfig {
        dir,
        keep: Keep::Run,
        max_bytes: 1,
        max_bytes_per_day: 1,
        keep_free: 0,
        page: 256,
        origin: String::new(),
    }));
}

// rust-embed needs ui/dist to exist at compile time. On a fresh checkout the
// frontend may not be built yet: leave a page that says how to build it.
fn main() {
    let dist = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../ui/dist");
    if !dist.join("index.html").exists() {
        let _ = std::fs::create_dir_all(&dist);
        let _ = std::fs::write(
            dist.join("index.html"),
            "<!doctype html><meta charset=utf-8><title>mp3 to midi</title>\
             <p style=\"font:16px system-ui;margin:48px\">The interface isn't built yet. Run \
             <code>npm install && npm run build</code> in <code>ui/</code>, then rebuild the app.</p>",
        );
    }
    println!("cargo:rerun-if-changed=../../ui/dist/index.html");
}

# crystal

A 2D phase-field crystal model of crystal growth and grain boundaries (Elder et al. 2002; Elder and Grant 2004), written from the published equations.

This is the engine behind [crystal](https://modlit.io/crystal/), which runs in the browser as WebAssembly, with nothing to install. The write-up is at [modlit.io/projects/crystal](https://modlit.io/projects/crystal/): *Crystal growth and grain boundaries with the phase-field crystal model*.

Inspired by [pyPFC](https://github.com/HHallb/pyPFC).

## How it's checked

About 300 lines of Rust, compiled to a quarter of a megabyte of WebAssembly.

## Build

You need Rust (via [rustup](https://rustup.rs)) and the WebAssembly target:

```
rustup target add wasm32-unknown-unknown
cargo test --release
cargo build --release --target wasm32-unknown-unknown
```

The engine is then `target/wasm32-unknown-unknown/release/crystal.wasm`, the file the page loads.

## Licence

MIT, see [LICENSE](LICENSE).

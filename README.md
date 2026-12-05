# Legion

Legion is a UCI chess engine written in Rust. Its NNUE with native win/draw/loss output is embedded in the executable and requires no separate network file.

## Windows x86-64

| Build | CPU requirement |
| --- | --- |
| `legion-x86-64-v3.exe` | x86-64-v3, including AVX2 |
| `legion-x86-64-v2.exe` | x86-64-v2. Use this compatibility build on supported CPUs without AVX2. |

Add the executable as a UCI engine in your chess GUI or tournament manager.

## Build from source

```sh
cargo build --release
```

The engine is in `target/release/` as `legion` or `legion.exe`. Run it with the `bench` argument to benchmark the engine.

## UCI options

| Option | Default | Values |
| --- | --- | --- |
| `Hash` | 64 MB | 1–4096 MB |
| `Threads` | 1 | 1–64 |
| `MultiPV` | 1 | 1–32 |
| `Ponder` | false | true / false |
| `UCI_ShowWDL` | false | true / false |
| `NNUE` | true | true / false |
| `EvalFile` | builtin | `builtin` or path to a `.nnue` file (`512`, `128`, or `64`) |
| `DrawBias` | 0 | −300–300 |
| `QsEvasiones` | 4 | 0–256 |
| `ApuroBias` | 0 | 0–300 |
| `ApuroMs` | 400 ms | 0–60,000 ms |
| `Move Overhead` | 30 ms | 0–5,000 ms |
| `ExperienceFile` | empty | File path |
| `ExperienceReadOnly` | false | true / false |
| `GameResult` | empty | `win`, `loss`, or `draw` from the engine's perspective |

## License

Legion and its embedded NNUE are released under the GNU General Public License v3.0. See [LICENSE](LICENSE).

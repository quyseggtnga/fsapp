# Agents Guide: Local Face Swap Engine

> Nguồn chỉ dẫn chung cho mọi coding agent (Codex, Claude Code, ...), áp dụng trong toàn bộ repository.
> Codex đọc `AGENTS.md`; nếu dùng Claude Code, `CLAUDE.md` ở cùng cấp chỉ chứa `@AGENTS.md`.
> Không sao chép/fork quy tắc dự án thành các bộ hướng dẫn khác nhau cho từng agent.

## Project Context
- Xây dựng **Local Face Swap Engine** bằng **Python**, xử lý ảnh local/offline-first: nhận `source_image` (khuôn mặt nguồn) và `target_image` (ảnh đích), tạo ảnh thay danh tính khuôn mặt trong khi giữ tối đa pose, expression, ánh sáng, bố cục và nền của target.
- **CLI-first, CPU-compatible, low-VRAM, modular, embeddable, video-ready**. Ưu tiên ảnh chân thực và identity preservation, sau đó tối ưu tốc độ/chi phí trên cơ sở benchmark. Không triển khai GUI, realtime hay video trước khi image pipeline hoạt động ổn định.
- Baseline nghiên cứu dự kiến: **InSwapper 128 + ONNX Runtime + face analysis tương thích + OpenCV composition**. Đây **không** phải mặc định cho commercial release: license pretrained weights và các model phụ trợ phải được xác minh riêng.
- Không có benchmark/hardware guarantee mặc định. Mọi số liệu latency, FPS, RAM/VRAM, quality phải được đo và ghi điều kiện đo; không tự suy đoán.

## Source of Truth & Context Forwarding
- Trước khi sửa code, đọc `README.md` và tài liệu `docs/` liên quan đến task, **nếu các file đó tồn tại**; không tự khẳng định một tài liệu chưa có đã được triển khai/kiểm thử.
- Bộ tài liệu kế hoạch tham chiếu (nếu có trong repo):
  - `01_model_selection_and_licensing.md` — model, giới hạn, quyền sử dụng code/weights.
  - `02_architecture_and_package_design.md` — modules, public API, lifecycle.
  - `03_cli_mvp_implementation_plan.md` — CLI, image pipeline, error handling.
  - `04_quality_pipeline_and_optimization.md` — alignment, mask, color, blending, restoration.
  - `05_performance_hardware_and_optimization.md` — CPU/GPU, bộ nhớ, runtime.
  - `06_benchmark_and_evaluation.md` — dataset, metrics, regression gates.
  - `07_video_extension_and_release.md` — tracking, temporal, packaging, release.
- Có `AGENTS.md` tại thư mục con thì đọc trước khi làm tại đó. Ưu tiên hướng dẫn gần code hơn, nhưng không được âm thầm nới lỏng guardrail về **license, privacy, security, data/identity, repo boundary** tại root. Nếu xung đột quan trọng, nêu rõ và xin quyết định.
- Mọi file hướng dẫn chung phải đặt tên `AGENTS.md`; `CLAUDE.md` ở cùng cấp chỉ chứa `@AGENTS.md`. Khi chia task cho sub-agent, forward các quy tắc có liên quan.

## Working Principles
- Hoàn thành **end-to-end CPU CLI** trước khi tinh chỉnh model phức tạp; ưu tiên thay đổi nhỏ, đo được, kiểm thử được. Không tự thêm microservices, database, cloud inference, GUI hoặc training pipeline chỉ để “future-proof”.
- Tách rời CLI, use-case/orchestration, face analysis, swap backend, quality/composition, runtime và IO. Không để CLI phụ thuộc trực tiếp vào chi tiết tensor/model.
- Code rõ tên theo trách nhiệm; hạn chế abstraction chưa có nhu cầu. Không tạo `utils`/`helpers` chứa logic lẫn lộn; không duplicate logic giữa CLI, Python API, batch và video.
- Mỗi thay đổi đáng kể phải có test tương ứng và ghi rõ cách xác minh. Không coi pseudo-code trong plan là implementation chạy được.
- Khi có đánh đổi, ưu tiên **tính đúng đắn, sự giống nguồn và tính chân thực** hơn tối ưu tốc độ chưa được chứng minh; không tối ưu làm sai hình ảnh rồi che lỗi bằng enhancer.

## Architecture Standards
- Sử dụng package Python dạng `src/localfaceswap/`, build bằng `pyproject.toml`; CLI entry point dự kiến `faceswap`. Core package không phụ thuộc GUI/framework web.
- Các boundary chính:
  - `io/`: đọc/ghi ảnh, EXIF orientation, color format, output atomic write.
  - `analysis/`: detection, landmarks, alignment, face selection, identity encoding.
  - `backends/`: adapter model, model-specific preprocessing/inference/decoding.
  - `processing/`: masks, occlusion, color correction, blending, optional restoration.
  - `runtime/`: ONNX Runtime sessions, providers, model registry/cache, integrity checks.
  - `core/`: orchestration, policy/config, result metadata; `api.py` là public API.
  - `video/`: decode/track/temporal/encode; chỉ bổ sung khi image core ổn định.
- Không giả định mọi model dùng cùng embedding, alignment template, crop size, normalization hoặc input/output tensor. Backend adapter phải khai báo contract riêng; kiểm tra shape/dtype/range trước và sau inference.
- API công khai hướng tới `FaceSwapper`, `SwapConfig`, `SwapResult`, `swap_image(...)`, `swap_array(...)`, tiếp theo `swap_batch(...)` và `swap_video(...)`. Không thay đổi API công khai tùy tiện; cập nhật examples/tests khi cần.
- Quy ước public NumPy image: `RGB`, `uint8`, `H x W x 3`. Chuyển `BGR` tại ranh giới OpenCV; không sửa inplace array của caller nếu không được yêu cầu. Ảnh output giữ kích thước target, chỉ thay vùng xử lý.

## Image Pipeline Invariants
- Pipeline mặc định: **validate -> load/orient -> detect/select -> align -> encode source identity -> swap inference -> mask/occlusion -> color/lighting correction -> inverse warp/composite -> optional restoration phù hợp -> validate/save**. Thứ tự restoration cụ thể có thể điều chỉnh qua thử nghiệm, nhưng phải nhất quán với cách đánh giá identity/quality.
- Không resize toàn bộ target theo input của swapper. Chỉ crop/align vùng mặt, inference ở kích thước model yêu cầu, inverse warp về tọa độ ảnh gốc.
- Face selection có quy tắc ổn định (`index`, `largest`, `center`). Không chọn ngẫu nhiên khi có nhiều mặt; `--source-face-index` và `--target-face-index` phải được validate. Không có face hoặc landmarks không hợp lệ thì trả lỗi có type/code rõ.
- Luôn bảo toàn **forward/inverse transform** và kiểm tra round-trip alignment khi chỉnh logic warp. Bảo đảm mask trong `[0,1]`, feather hợp lý, không tạo đường viền đen và không sửa background ngoài vùng cho phép.
- Bắt đầu với **alpha blending + soft mask**; thêm landmark mask, face parsing, occlusion-aware mask, LAB matching, Poisson blending hoặc restoration **chỉ khi A/B benchmark cho thấy có lợi**.
- Face enhancement không bật mặc định cho CPU/minimal profile; nếu bật, kiểm tra **identity drift**, texture và latency. Không coi ảnh sắc nét hơn là mặc nhiên chân thực hơn.

## Model, Runtime & Licensing Rules
- Phải **phân biệt license code, weights, dataset và third-party dependencies**. MIT/Apache-2.0 của repository không cấp quyền thương mại cho mọi pretrained weights.
- InSwapper/InsightFace pretrained models có hạn chế phi thương mại theo chính sách công khai; chỉ dùng trong phạm vi được cấp phép. `UNVERIFIED` hoặc `RESTRICTED` **không được bundle vào production/commercial build** khi chưa có bằng chứng hợp lệ.
- Model manifest tối thiểu: `model_id`, `version`, `source`, `sha256`, `file_path`, `input_contract`, `providers`, `weights_license`, `commercial_allowed`, `distribution_allowed`, `evidence`. Mặc định fail closed với asset/manifest không hợp lệ.
- Không tự tải model khi import package, CLI startup hoặc inference. Nếu task cần tải asset, xác định URL nguồn chính thức và yêu cầu/quy định license trước; tải về cache có kiểm tra checksum và không commit weights không được phép.
- Runtime dùng **ONNX Runtime** khi backend hỗ trợ: CPUExecutionProvider là baseline; CUDA là optional. Khi user yêu cầu CUDA với `strict_provider`, không im lặng chuyển sang CPU. Kiểm tra session providers thực tế và fallback node qua profiling khi cần.
- Không cài `onnxruntime` và `onnxruntime-gpu` một cách vô thức vào cùng environment. Pin Python/dependency/model versions sau khi chạy integration test; phân tách optional extras cho CLI/GPU/video/dev.
- Không nhúng license claim hoặc benchmark chưa kiểm chứng vào docs/release notes. Ghi rõ `research-only`, `unverified`, `not benchmarked` khi cần.

## CLI & Python SDK Standards
- Lệnh cốt lõi hướng tới:
  - `faceswap swap --source ... --target ... --output ... --backend ... --device cpu`
  - `faceswap inspect --image ...`
  - `faceswap doctor`
  - `faceswap models list|verify`
  - `faceswap benchmark --dataset ...`
- CLI parse/validate args, gọi service/API và map typed errors thành exit codes; không tái triển khai pipeline trong `cli.py`.
- Config precedence: **CLI args > environment > YAML file > defaults**; validate schema. Khi thêm biến môi trường, cập nhật `.env.example` với placeholder, không ghi secrets thật.
- Lỗi chuyên biệt tối thiểu: invalid image, face not found, ambiguous/invalid face selection, model load/hash/license failure, unsupported provider, inference failure, output write failure. Không nuốt exception; không in stack trace chứa dữ liệu nhạy cảm khi chạy production.
- Public API có context manager/`close()` để giải phóng session và resources; model session được khởi tạo một lần và tái sử dụng qua nhiều lần gọi.

## Performance & Resource Guardrails
- **Đo trước khi tối ưu**: profile từng stage; tách model initialization/cold start/warm inference/end-to-end, IO và image encoding. Ghi P50/P95, throughput, failure rate, peak RAM/VRAM cùng hardware/version/config.
- Ưu tiên tối ưu theo thứ tự: session reuse -> cache source embedding -> tránh detect/copy thừa -> detection ở resolution phù hợp -> crop-only processing -> thread tuning -> conditional enhancement -> FP16/INT8 -> I/O Binding/parallelism.
- Không tuyên bố CPU real-time, 4GB VRAM đủ, FPS hoặc latency cụ thể nếu chưa benchmark đúng máy. Profile mục tiêu không phải cam kết phần cứng tối thiểu.
- Đánh giá FP16/INT8 bằng cả **output quality và latency/memory**; quantization có thể giảm identity/texture, và FP16 không mặc nhiên nhanh hơn trên CPU.
- Giới hạn concurrency và queue sizes; không load cả batch/video vào RAM. Với low-VRAM, mặc định một inference worker và chỉ load component cần thiết. Tránh CPU thread oversubscription và duplicate GPU sessions.
- Batch dùng chung source identity phải extract/cache một lần trong thời hạn xử lý; không lưu embedding lâu dài khi không cần.

## Benchmark & Quality Gates
- Benchmark dataset gồm frontal, three-quarter/extreme pose, glasses, hair/beard, occlusion, low-res, blur, varied expressions/lighting/skin tone, multiple faces. Chỉ dùng dữ liệu có quyền sử dụng và consent phù hợp.
- Tách **smoke, development, final evaluation**; không tune trên final dataset. Cố định model hash, dataset split, config, hardware và runtime. Không loại bỏ failure/outlier chỉ để làm đẹp số liệu.
- Đánh giá chất lượng bằng **human realism**, identity similarity, blending artifact rate, background preservation, alignment accuracy và robustness. Không chỉ dựa vào cosine similarity/độ nét; threshold phải hiệu chỉnh bằng tập validation.
- Khi chỉnh detector, swapper, mask, color, enhancer hoặc precision, chạy regression CPU end-to-end và các edge cases liên quan; với CUDA cần GPU integration test trên runner phù hợp hoặc đánh dấu chưa kiểm chứng.
- Các bước kiểm thử tối thiểu: corrupt/no-face/multi-face inputs, orientation, model missing/hash mismatch, wrong provider, invalid config, inverse warp, mask bounds, unchanged background, repeated batch memory, wheel install/CLI import.
- Mọi benchmark/report phải phân biệt **đã đo** và **mục tiêu**, không bịa kết quả. Nếu thiếu máy GPU thì báo `NOT TESTED` thay vì ghi pass.

## Video Extension Rules
- Chỉ bắt đầu video sau khi image pipeline và public API ổn định; tái sử dụng swap engine, composer và source identity/session giữa frames.
- Video pipeline: `ffprobe -> decode -> scene cuts -> detect/track/associate -> align/swap/compose -> temporal consistency -> encode -> audio mux/validation`.
- Tracking phải giữ track ID ổn định, có re-detection và policy khi mất track; không tự swap nhầm người sau occlusion hoặc scene cut. Reset tracking/temporal buffers tại scene cut.
- Temporal smoothing cho landmarks/masks/colors phải xét motion và confidence; tránh ghosting/lag. Không re-encode source identity từ từng frame kết quả.
- Sử dụng bounded queues, giữ frame order/timestamps, kiểm tra VFR nếu có; xác minh output duration, audio sync, codec/container. Không giả định chạy frame-by-frame độc lập là đủ để đạt video realism.

## Security, Privacy & Consent
- Xử lý ảnh local theo mặc định. Không upload ảnh, face crops hoặc embeddings sang API/cloud, telemetry, analytics, log hay crash report trừ khi user yêu cầu rõ và có policy phù hợp.
- Không log/display embedding, nội dung ảnh, dữ liệu sinh trắc hoặc đường dẫn nhạy cảm ở mức mặc định. Debug artifacts phải opt-in, tách thư mục, có hướng dẫn xóa.
- Validate ảnh theo **nội dung thực**, giới hạn byte/pixel/frame; bảo vệ trước malformed image, zip/decompression bomb và đường dẫn file không an toàn. Chỉ load model từ nguồn tin cậy; kiểm tra checksum. Cẩn trọng với định dạng pickle/checkpoint có thể thực thi code.
- Chỉ dùng ảnh khi có quyền/đồng ý phù hợp; không xây workflow nhằm giả mạo, quấy rối hay gây hiểu nhầm. Khi phát hành, có thông báo nội dung đã chỉnh sửa/provenance hoặc watermark phù hợp; không coi metadata là bằng chứng không thể bị xóa.
- Nếu tích hợp vào ứng dụng phục vụ nhiều người dùng, bảo đảm isolation cho file/cache/job của từng người và cơ chế dọn tài nguyên. Không lưu lâu dài embeddings khi không cần.

## Secrets & Credentials Handling
- Áp dụng cho code, scripts, tests, docs, configs và mọi nội dung sinh ra: không hard-code API keys, access tokens, private keys, passwords, signed URLs có credential hoặc secrets thật.
- Secret chỉ đọc qua config/env/secret manager, không commit `.env` thật; `.env.example` chỉ có tên biến và placeholder `CHANGE_ME`.
- Test dùng giá trị giả. Không log secrets kể cả debug. Nếu thấy secret thật trong repo/prompt/file: dừng sử dụng, cảnh báo, đề xuất rotate/revoke; không âm thầm tái sử dụng.

## Testing, CI & Packaging
- CI tối thiểu: formatting/lint, type checking ở module quan trọng, unit tests, CPU integration smoke, package build/install test. GPU/video integration tests trên môi trường tương ứng; không bắt buộc GPU trong CI CPU-only.
- Python API phải chạy trong virtual environment sạch sau khi build wheel. Không assume editable install hoặc local path là môi trường production.
- Mọi thay đổi public API cần test/example. Mọi bug ở alignment/mask/model provider cần regression test tối thiểu. Không dùng ảnh mặt người thật không có quyền trong fixtures public; ưu tiên synthetic/consented fixtures.
- Release checklist: license inventory, model checksum/provenance, dependency lock/SBOM khi phù hợp, test report, CPU/GPU benchmark record, privacy review, packaging validation và changelog.

## Milestones & Scope Priority
1. **M1 — Foundation:** package, CLI skeleton, config, runtime diagnostics, license/model registry.
2. **M2 — Image MVP:** validate/load, detect/align/identity, ONNX swap, mask/blend, CPU end-to-end.
3. **M3 — Quality:** improve alignment, masks, color, optional restoration và realism evaluation.
4. **M4 — Benchmark/Performance:** stage profiling, P50/P95, RAM/VRAM, CPU tuning, optional CUDA/FP16, compare backends.
5. **M5 — SDK:** stable public API, array/batch interface, wheel, documentation/tests.
6. **M6 — Video:** tracking, temporal stability, FFmpeg IO, audio preservation, video benchmarks.
7. **M7 — Release:** security/privacy/license review, regression/packaging, production-ready artifacts.
- Benchmark cơ sở và license audit chạy **xuyên suốt** từ M1/M2; không đợi riêng M4/M7 mới thực hiện.
- Không nhảy milestone hoặc mở rộng scope khi còn lỗi blocking ở CPU image MVP; nêu rõ dependency và risk trước khi làm.

## Repo Boundary & Tool Safety
- Mọi thay đổi code/config/docs/scripts/build artifacts chỉ trong **repository hiện tại**, không hard-code đường dẫn dự án cũ (`/shopee`) hoặc tự giả định đường dẫn root. Dùng đường dẫn tương đối từ repo root.
- Không sửa global Python/pip/git config, OS registry, system environment, CUDA driver, ứng dụng khác, Docker Desktop hoặc process ngoài dự án trừ khi được user chấp thuận rõ.
- Chẩn đoán read-only ngoài repo được phép nếu cần; **mọi hành động thay đổi trạng thái ngoài repo** (cài/gỡ global packages, kill process, chỉnh PATH, sửa file hệ thống) phải hỏi trước.
- Các file tạm trong scratchpad không được coi là output của repo. Không tạo/ghi đè dữ liệu người dùng ngoài output path đã thống nhất. Không commit model weights/dataset private hay benchmark outputs chứa khuôn mặt khi chưa có quyền.

## Final Guardrails
- Ưu tiên **CLI CPU image swapping hoạt động thật** rồi mới tối ưu và mở rộng; không tự nhận “done” khi mới có interface/pseudocode hoặc smoke test chưa chạy.
- Nếu thay đổi làm giảm realism/identity, tăng memory ngoài ngân sách hoặc khiến model không hợp lệ về license, phải báo trade-off và không âm thầm chấp nhận.
- Nếu rule tại đây xung đột với README/tài liệu mới hơn, bảo toàn guardrail an toàn/license/privacy; nêu xung đột để user quyết định trước khi thay đổi cách triển khai.

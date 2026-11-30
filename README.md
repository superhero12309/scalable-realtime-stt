# Scalable Concurrent Real-Time Speech-to-Text

Dự án dùng NVIDIA NeMo FastConformer + RNN-T, ưu tiên kiểm chứng từng giai
đoạn trên RTX 4060 Laptop 8 GB. Checkpoint mặc định nhận dạng **tiếng Anh**;
không tuyên bố hỗ trợ tiếng Việt. Tài liệu này viết bằng tiếng Việt.

Đã kiểm chứng Phase 0, native cache-aware streaming, các phiên độc lập và
**true GPU batching** dùng chung một model. Có client benchmark phát audio
đúng tốc độ thực, tự dừng tăng tải khi vượt ngưỡng độ trễ hoặc bộ nhớ.

```text
Tệp âm thanh → đọc/mono/resample 16 kHz → NeMo FastConformer → RNN-T → văn bản + RTF

Microphone/tab → AudioWorklet (PCM float32) → WebSocket → resample liên tục
  → STFT có overlap → chunk features → encoder cache + RNN-T hypothesis → văn bản
```

`asr.py` chứa CLI, kiểm tra môi trường, chuẩn hóa âm thanh, nạp một model và
đo suy luận. `requirements.txt` giữ các dependency trực tiếp. `tests/test_asr.py`
kiểm tra âm thanh mà không tải model. `app.py` quản lý FastAPI, WebSocket và
vòng đời phiên. `static/index.html` là giao diện không framework;
`static/worklet.js` thu âm PCM. `tests/test_streaming.py` kiểm tra model thật,
`tests/test_websocket.py` kiểm tra server thật; cả hai nhóm cần bật riêng.
`scheduler.py` giữ tối đa một tác vụ mỗi phiên và luân phiên FIFO giữa
các phiên, dùng một worker GPU chung.
`benchmark.py` tạo các client WebSocket có pacing, đo và lưu JSON/Markdown.

## Môi trường và cài đặt

Chạy trong **Ubuntu WSL2**, không dùng Python Windows hiện tại. Kiểm tra ban
đầu: Windows Python 3.10.11, PyTorch 2.12.0+cpu, không có NeMo; driver
581.29 nhìn thấy RTX 4060 Laptop 8188 MiB. WSL2 Ubuntu có Python 3.12.3 và
nhìn thấy cùng GPU. Con số CUDA trên `nvidia-smi` là mức driver hỗ trợ,
không có nghĩa PyTorch hiện tại có CUDA.

Từ PowerShell:

```powershell
wsl -d Ubuntu
```

Trong Ubuntu:

```bash
cd '/mnt/d/CS232 - Concurrent Speech-to-text/scalable reatime_demo'
# Chỉ cần lệnh apt nếu các thư viện hệ thống chưa được cài.
sudo apt-get update
sudo apt-get install -y python3-venv python3-dev build-essential libsndfile1 ffmpeg
python3 -m venv ~/.venvs/scalable-stt
source ~/.venvs/scalable-stt/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python asr.py --check-env
```

Chọn NeMo 2.5.3 với API có thể đối chiếu theo tag; PyTorch 2.7.1 dùng CUDA
12.8. Cấu hình này đã chạy được model trên máy này.
Pin thêm `datasets==3.6.0`, `pyarrow==20.0.0`: lượt chạy đầu thất bại vì
Arrow 26.0.1 cần NumPy 2, trong khi NeMo ASR 2.5.3 yêu cầu NumPy <2.
Không cài toàn bộ extra `all`. Cần Internet cho lần tải dependency và model
đầu tiên; model được cache bởi Hugging Face/NeMo ngoài Git repository.

## Chạy Phase 0

```bash
source ~/.venvs/scalable-stt/bin/activate
cd '/mnt/d/CS232 - Concurrent Speech-to-text/scalable reatime_demo'
python asr.py '/mnt/d/CS232 - Concurrent Speech-to-text/verification_audio.wav' --device cuda --warmup --output results/phase0.json
python -m unittest discover -s tests -v
```

Kết quả thực đo ngày 01/12/2026, một lượt đã warmup, FP32, RTX 4060 Laptop:

| Tệp | Âm thanh (s) | Suy luận (s) | RTF | Peak allocated / reserved (MiB) |
| --- | ---: | ---: | ---: | ---: |
| `jfk.flac` | 11.000 | 0.07594 | 0.006904 | 536.78 / 620.00 |

Transcript thực: `and so my fellow americans ask not what your country can do
for you ask what you can do for your country`. Đây là phép đo nhận dạng tệp,
không phải benchmark streaming hay số người dùng đồng thời. Bốn kiểm thử âm
thanh đều đạt; `pip check` không báo dependency hỏng sau khi sửa Arrow.
JSON đầy đủ ở `results/phase0-jfk.json` (không đưa vào Git). Có thể tải lại
[mẫu JFK trong bộ kiểm thử Whisper](https://github.com/openai/whisper/blob/main/tests/jfk.flac):

```bash
mkdir -p results
curl -L https://raw.githubusercontent.com/openai/whisper/main/tests/jfk.flac -o results/jfk.flac
python asr.py results/jfk.flac --device cuda --warmup --output results/phase0-jfk.json
```

Hoặc dùng tệp tiếng Anh của bạn:

```bash
python asr.py /path/to/speech.wav --device cuda
python asr.py /path/to/speech.wav --model nvidia/stt_en_fastconformer_hybrid_large_streaming_multi
```

CLI in thời lượng, thời gian suy luận, RTF và transcript thực. `--output`
lưu JSON có môi trường và bộ nhớ GPU. `--warmup` chạy thêm một lượt không
đưa vào số đo; tùy chọn này tốn thêm thời gian. Suy luận dùng FP32 và
`torch.inference_mode()`; chưa đánh giá mixed precision.

RTF = thời gian suy luận / thời lượng âm thanh. Đồng bộ CUDA trước và sau
suy luận để tránh đo riêng thời gian khởi chạy kernel. Số đo bao gồm phần
xử lý bên trong `model.transcribe()`, không phải thời gian kernel GPU thuần;
không gồm tải model, mono/resample hoặc ghi WAV tạm. Model được nạp một lần
cho mỗi tiến trình CLI. Không đặt giới hạn RTF giả định cho GPU của bạn.

Đầu vào được đọc bằng libsndfile, gộp kênh bằng trung bình và resample bằng
polyphase một lần cho cả tệp. Tệp rỗng và NaN/Inf bị từ chối. CLI dùng WAV
tạm kiểu FLOAT và xóa khi kết thúc, kể cả khi suy luận lỗi. Các định dạng
libsndfile không đọc được phải chuyển sang WAV trước:

```bash
ffmpeg -i input.m4a -ac 1 -ar 16000 speech.wav
```

## Lộ trình sau khi Phase 0 đạt

1. Phase 1 (đã đạt): FastAPI/WebSocket, AudioWorklet và cache-aware streaming
   cho một người dùng; quyền tab audio cần kiểm tra thủ công.
2. Phase 2 (đã đạt): tách buffer/cache/hypothesis cho từng phiên, dùng chung model,
   worker GPU tuần tự; kiểm thử lần lượt hai rồi bốn người dùng.
3. Phase 3 (đã đạt): scheduler công bằng, hàng đợi có giới hạn và true
   dynamic batching đã kiểm tra với hai/bốn trạng thái trong một model call.
4. Phase 4 (đã đo): client phát âm thanh theo thời gian thực; tăng 1/2/4/8/16/32
   người dùng khi độ trễ và VRAM cho phép. Đo trung bình/P95 độ trễ, queue,
   RTF, throughput, bộ nhớ, quá tải và công bằng.

## Chạy live transcription (Phase 1–2)

```bash
source ~/.venvs/scalable-stt/bin/activate
cd '/mnt/d/CS232 - Concurrent Speech-to-text/scalable reatime_demo'
python app.py
```

Mở `http://localhost:8000` bằng Chrome/Edge trên Windows. Nhấn **Start
Microphone**, cho phép microphone rồi nói tiếng Anh. Nhấn **Stop** để flush
resampler, features cuối và gửi bản ghi hoàn tất. Transcript tạm thay thế
toàn bộ hypothesis hiện tại; chỉ thêm một bản ghi final khi dừng, tránh
ghép lặp từ giữa các chunk. Bản ghi mới có cache và hypothesis mới.
Chưa tách câu dựa trên VAD; mỗi lần Start/Stop là một final segment.

Để thu tab: nhấn **Share Tab Audio**, chọn một tab đang phát tiếng Anh và
bật **Share tab audio**. Nếu trình duyệt không cấp audio track, giao diện
báo lỗi và giải phóng các track. Không tải video YouTube. Việc chọn tab và
quyền chia sẻ âm thanh phụ thuộc trình duyệt/hệ điều hành; cần kiểm tra
thủ công trên trình duyệt của bạn. HTTPS hoặc localhost là điều kiện để
browser cấp quyền microphone/AudioWorklet.

Chạy **một tiến trình**, không dùng nhiều Uvicorn workers hay reload khi đo:
model được nạp đúng một lần khi server khởi động. Một worker thread thực
hiện các thao tác model. Mỗi WebSocket có UUID riêng và một `StreamState`
riêng chứa waveform buffer, features, encoder cache, RNN-T hypothesis và text.
Một phiên chỉ có một tác vụ đang chờ worker, giữ thứ tự các chunk; các phiên
khác có thể chờ worker này mà không nhân bản model. Giới hạn mặc định bốn
phiên; phiên vượt giới hạn bị từ chối bằng lỗi và WebSocket code 1013.
`GET /health` cho biết số phiên đang hoạt động và model/device.

Các biến môi trường tùy chọn (đặt trước `python app.py`):

| Biến | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `STT_MODEL` | checkpoint nêu trên | Model 16 kHz tương thích cache-aware |
| `STT_DEVICE` | `auto` | `cuda`, `cpu` hoặc tự chọn |
| `STT_LOOKAHEAD` | `1` | right context; model hỗ trợ 0/1/6/13 |
| `STT_HOST` / `STT_PORT` | `127.0.0.1` / `8000` | địa chỉ server |
| `STT_MAX_FRAME_SECONDS` | `0.5` | giới hạn mỗi gói PCM |
| `STT_IDLE_TIMEOUT` | `120` | ngắt phiên không gửi dữ liệu (s) |
| `STT_MAX_SESSIONS` | `4` | giới hạn số kết nối đang giữ state |
| `STT_BATCHING` | `1` | `0` để đối chiếu worker tuần tự, `1` để gom GPU batch |
| `STT_MAX_BATCH_SIZE` | `4` | giới hạn gom các phiên khác nhau |
| `STT_MAX_WAIT_MS` | `30` | deadline gom batch từ tác vụ đầu tiên (ms) |

Worklet gộp kênh thành mono, gửi gói 80 ms và báo sample rate thực của
AudioContext. Server cũng nhận được stereo interleaved khi client khác báo
`channels=2`. `soxr.ResampleStream` giữ trạng thái qua các gói. Features
được trích từ cửa sổ WAV có overlap STFT và một mẫu ngữ cảnh preemphasis,
chỉ phát features đã có đủ ngữ cảnh phải. Kiểm thử so sánh với tiền xử lý
cả tín hiệu để phát hiện mất/lặp features ở ranh giới gói.

Model mặc định `normalize=NA`. Checkpoint yêu cầu global normalization,
STFT kiểu khác hoặc frame splicing chưa được hỗ trợ và bị từ chối rõ ràng.
Với right context 1, cấu hình thật là chunk features `[9,16]`, pre-encoder
context `[0,9]`, bỏ hai pre-encoded steps từ chunk thứ hai. Các con số được
đọc từ `encoder.streaming_cfg`; không đặt lại cache theo thời gian.
Encoder attention/convolution cache và RNN-T hypothesis được truyền lại vào
`conformer_stream_step()`, không gọi lại `transcribe()` cho lịch sử âm thanh.
Đuôi ngắn hơn minimum sampling frames được pad khi Stop để flush.

Server chỉ đọc tiếp khi xử lý xong gói hiện tại: WebSocket queue giới hạn
tám gói, mỗi gói tối đa 1 MiB ở transport và tối đa 0.5 s ở ứng dụng.
Browser dừng nếu pending send vượt khoảng hai giây. Server ngắt client
không nhận kết quả trong năm giây. Không âm thầm bỏ chunk. Đóng socket sẽ
xóa tham chiếu phiên và cache; bộ nhớ reserved của PyTorch có thể vẫn giữ
cho lần sử dụng sau. Transcript/hypothesis tăng theo số từ, dù audio và
feature buffers luôn có giới hạn.

```bash
# Không tải model; nhóm cần GPU/server được báo skipped một cách rõ ràng.
python -m unittest discover -s tests -v
# Kiểm tra features, silence, recording lặp, cache, speech xuyên nhiều chunk.
STT_TEST_MODEL=1 python -m unittest discover -s tests -v
# Mở app.py ở terminal khác trước khi chạy.
STT_TEST_SERVER=1 python -m unittest discover -s tests -v
```

Kiểm thử WebSocket đã đạt: phát mẫu JFK ở tốc độ thực, partial/final,
reconnect, client thứ hai, stereo 48 kHz, recording silence lặp và gói quá
lớn. Kiểm thử Chrome với âm thanh prerecorded đã đi qua microphone capture
giả lập → AudioWorklet → server → transcript, Stop rồi Start lại; không có
JavaScript error. Ảnh kiểm tra ở `results/browser.png`. Đây không phải xác
nhận microphone vật lý hoặc thao tác chọn tab của người dùng.
Phase 2 đã kiểm tra hai rồi bốn người dùng đồng thời, phát JFK xen kẽ với
silence ở tốc độ thực. Mỗi update có đúng session ID; phiên silence luôn
rỗng trong khi phiên speech có nội dung đúng. Kiểm tra giới hạn phiên,
disconnect/reconnect, stereo/resample và Stop đều đạt. Tổng chín kiểm thử
audio/network đạt, bốn kiểm thử model riêng được báo skipped trong lượt
network (đã chạy đạt bằng lệnh model ở trên).
Tám kiểm thử audio/model đã đạt, bao gồm bốn phút audio silence chạy tăng
tốc với hơn 1000 bước suy luận, xác nhận audio/features/context có giới hạn
và không reset cache. Đây là kiểm tra tính đúng, không phải benchmark real-time.

## Benchmark (Phase 4)

Dùng hai terminal Ubuntu. Trong terminal server, chạy baseline tuần tự:

```bash
source ~/.venvs/scalable-stt/bin/activate
cd '/mnt/d/CS232 - Concurrent Speech-to-text/scalable reatime_demo'
STT_BATCHING=0 STT_MAX_SESSIONS=32 python app.py
```

Trong terminal client cùng thư mục/venv:

```bash
python benchmark.py results/jfk.flac --output results/benchmark-sequential.json
```

Dừng server bằng Ctrl+C, khởi động lại với batching rồi chạy client lại:

```bash
# Terminal server
STT_BATCHING=1 STT_MAX_SESSIONS=32 python app.py
# Terminal client
python benchmark.py results/jfk.flac --output results/benchmark-batched.json
```

Danh sách mặc định là 1/2/4/8/16/32 người dùng, tăng theo thứ tự. Mỗi client
gửi mono PCM 16 kHz theo mốc kết thúc frame 80 ms, không dump cả tệp ngay
lập tức. Một coroutine nhận kết quả đồng thời với gửi. Đồng hồ client dùng
`perf_counter`; tất cả phiên đã handshake trước khi bắt đầu pacing chung.
Kết quả không bao gồm xin quyền browser, AudioWorklet hoặc resample từ
48 kHz trong browser; các phần đó được kiểm thử riêng.

Mỗi lượt có một giây silence warmup; counters reset trước từng mức tải.
P95 transcript delay vượt 1000 ms, lỗi phiên, cleanup chưa xong hoặc peak
reserved VRAM vượt 90% sẽ dừng tăng concurrency. Mức đang đo được hoàn tất
trước khi dừng, để giữ cả số liệu về backlog. Có thể chọn ngưỡng khác bằng
`--stop-p95-ms`; không coi 30 ms max-wait là cam kết latency toàn hệ thống.
Client chờ drain tối đa 30 s sau khi gửi Stop (`--drain-timeout`).

```bash
# Bài chạy dài hơn: 66 giây mỗi phiên, phù hợp đánh giá ổn định hơn.
python benchmark.py results/jfk.flac --repeat 6 --users 1 2 4 8 --output results/long-run.json
python benchmark.py --help
python -m pip freeze > results/environment-freeze.txt
```

Các giá trị được lưu trong JSON và bảng `.md` cùng tên:

- `gpu_ms`: CUDA-event elapsed và `inference_ms`: wall time của model call;
  tổng `server_after.metrics.gpu_time_ms` cộng đúng một lần mỗi batch.
- `chunk_latency_ms`: enqueue request → hoàn tất worker; `queue_wait_ms`:
  enqueue → dispatch. Có mean/P95 từ samples thực; queue ở đây không bao
  gồm dữ liệu còn chờ trong TCP/WebSocket transport.
- `transcript_latency_ms`: client nhận update trừ mốc playback của audio
  watermark đã đưa qua model. Bao gồm frame/chunk buffering, lookahead,
  transport, queue và model. Không phải word emission latency theo nhãn
  thời gian từ vựng; blank/unchanged hypotheses vẫn là update được đo.
- `gpu_compute_rtf`: tổng CUDA time / tổng audio đã xử lý. `wall_rtf`:
  wall time / tổng audio; throughput là nghịch đảo wall RTF. Vì phát theo
  thời gian thực, throughput một user xấp xỉ 1 dù GPU còn công suất.
- Peak allocated/reserved là bộ nhớ **PyTorch allocator**, không bao gồm
  desktop hoặc toàn bộ GPU driver/context. Active count được lấy sau khi
  tất cả client kết nối, cùng limit và model-call histogram thực.
- Lỗi/quá tải, số giây chưa xử lý, send lateness và transcript từng phiên.
  Không âm thầm drop audio: `dropped_audio_chunks=0` chỉ khi lượt không lỗi;
  nếu lỗi, trường này là `null` vì không suy đoán số chunk đã mất.
- Jain fairness dùng audio throughput từng phiên; gần 1 nghĩa completion
  throughput đồng đều. Cần xem thêm latency và samples từng phiên; fairness
  tốt không đồng nghĩa hệ thống vẫn theo kịp realtime.

Không suy ra streaming capacity từ RTF nhận dạng tệp Phase 0. Các phép đo
dưới đây là một lượt ngắn với JFK 11 s mỗi user, FP32, right context 1,
RTX 4060 Laptop/WSL2; không phải đánh giá WER hoặc capacity bền vững.
`cuda-python==12.8.0` đã được thêm sau khi log NeMo báo thiếu conditional
CUDA graph support; kiểm thử batch-vs-independent vẫn đạt sau thay đổi.
Lượt sơ bộ không có bindings được giữ riêng ở `results/*-no-graphs.*`.

Baseline tuần tự (ngày 01/12/2026):

| Users | Chunk mean/P95 ms | Queue mean/P95 ms | Transcript mean/P95 ms | Audio s/wall s | GPU RTF | Peak allocated MiB | Fairness | Errors |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 37.3/62.3 | 0.0/0.0 | 109.8/135.7 | 0.99 | 0.2088 | 502.4 | 1.0000 | 0 |
| 2 | 46.6/66.0 | 15.9/35.2 | 119.2/140.1 | 1.98 | 0.1690 | 505.0 | 1.0000 | 0 |
| 4 | 82.5/166.8 | 50.2/123.5 | 178.9/369.5 | 3.75 | 0.1822 | 510.2 | 1.0000 | 0 |
| 8 | 144.2/244.4 | 113.5/214.5 | 3770.4/6717.5 | 4.83 | 0.1695 | 520.6 | 1.0000 | 0 |

Baseline dừng sau 8 users vì P95 6717.5 ms vượt ngưỡng 1000 ms; không đo
16/32 ở chế độ này. Raw data ở `results/benchmark-sequential.json`.

Dynamic batching, max batch 4, max wait 30 ms (cùng ngày):

| Users | Chunk mean/P95 ms | Queue mean/P95 ms | Transcript mean/P95 ms | Audio s/wall s | GPU RTF | Peak allocated MiB | Fairness | Errors |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 74.3/93.5 | 31.2/31.6 | 147.1/166.9 | 0.99 | 0.2405 | 502.4 | 1.0000 | 0 |
| 2 | 83.6/105.6 | 31.3/31.7 | 165.5/259.1 | 1.97 | 0.1431 | 554.0 | 1.0000 | 0 |
| 4 | 47.9/74.4 | 0.5/1.0 | 123.1/149.4 | 3.97 | 0.0622 | 596.5 | 1.0000 | 0 |
| 8 | 54.1/75.9 | 18.3/38.6 | 128.1/153.5 | 7.90 | 0.0440 | 596.0 | 1.0000 | 0 |
| 16 | 97.5/149.7 | 61.0/113.2 | 391.1/603.2 | 15.02 | 0.0455 | 616.8 | 1.0000 | 0 |
| 32 | 179.3/289.6 | 143.2/253.4 | 6005.3/11220.2 | 15.34 | 0.0448 | 658.5 | 1.0000 | 0 |

Raw data ở `results/benchmark-batched.json`. Tất cả lượt có active count đúng
số user, không lỗi, không drop, đủ audio watermark 11 s mỗi phiên; Jain
fairness làm tròn là 1.0000. Max model batch ở chế độ tuần tự luôn là 1;
ở chế độ batching lần lượt là 1/2/4/4/4/4. Decoder báo `full_graph`.
32 users hoàn tất nhưng không theo kịp real-time: P95 11220.2 ms vượt ngưỡng,
nên không tăng thêm. Throughput gần như không tăng từ 16 lên 32, còn backlog
tăng mạnh; VRAM không phải giới hạn chính trong phép đo này.

Batching có overhead gom 30 ms khi chỉ có 1–2 phiên; baseline tuần tự có
latency thấp hơn ở các mức này. Với 8 phiên, batching giảm P95 từ 6717.5 ms
xuống 153.5 ms trong hai lượt ngắn đã đo. Kết quả 16 phiên không đủ chứng
minh phục vụ bền vững 16 người dùng: cần chạy dài và nhiều mẫu/người nói.

Kiểm tra dài bổ sung: bốn phiên, mỗi phiên phát JFK lặp sáu lần (66 s),
đúng tốc độ thực, không reset cache giữa các lần lặp:

| Users | Audio/user s | Chunk mean/P95 ms | Queue mean/P95 ms | Transcript mean/P95 ms | Audio s/wall s | GPU RTF | Peak allocated MiB | Errors |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 4 | 66 | 52.6/74.9 | 0.4/1.0 | 126.4/148.9 | 4.00 | 0.0644 | 585.6 | 0 |

Raw data ở `results/benchmark-long-batched.json`. Mặc định chỉ nhận bốn phiên
để ưu tiên demo ổn định; tăng `STT_MAX_SESSIONS` khi chủ động benchmark.

## Scheduler và GPU batching

Mỗi phiên chờ kết quả trước khi gửi tác vụ kế tiếp vào scheduler; tác vụ mới
vào cuối hàng đợi nên không thể chen lên trước các phiên đang chờ. Mỗi
per-user queue chứa tối đa một tác vụ. Scheduler đợi tối đa 30 ms tính từ
tác vụ đầu tiên, hoặc dispatch khi đủ bốn phiên. Giới hạn này chỉ là thời
gian gom batch, không phải cam kết tổng queue wait khi GPU đang bận.
Scheduler có giới hạn pending, hủy tác vụ trong queue khi client ngắt và
truyền lỗi worker về client. Sáu unit test không tải model đã đạt trên cả
Python Windows và WSL2, gồm lỗi worker và xác nhận scheduler không giữ lại
tham chiếu session đã hoàn tất trong lúc idle.

`STT_BATCHING=0` dùng đúng cùng đường suy luận với batch size 1 và wait 0,
là baseline tuần tự. `STT_BATCHING=1` gom được các phiên sẵn sàng: feature
preprocessing/resampling vẫn chạy theo từng phiên, nhưng encoder và RNN-T
chạy **một lần** trên tensor batch, không gọi model riêng cho từng người.

Model 2.5.3 có attention cache `[17,B,70,512]`, convolution cache
`[17,B,512,8]` và length `[B]`; ghép hai cache đầu trên trục 1, length trên
trục 0. Hypothesis là danh sách một phần tử mỗi phiên, hỗ trợ greedy batched
RNN-T. First chunk có `drop_extra_pre_encoded=0`, còn chunk tiếp theo cần
bỏ pre-encoded context; final chunk cũng có cờ keep-output khác. Những loại
không tương thích được tách nhóm. Features khác độ dài được pad và giữ
length thật. Sau một lần model call, cache được tách/copy về đúng phiên.
Không chỉnh sửa mã nguồn NeMo.

Kiểm thử model thật với batch 2/4 đã so sánh transcript chính xác với chạy
độc lập, gồm silence, các phiên bắt đầu lệch 0.8 s và kết thúc khác thời
điểm. Cache storage của
các phiên khác nhau; model-call count ít hơn tổng chunk count, batch size
thật có giá trị 2/4. `GET /health` công bố histogram batch thực để kiểm tra
trường hợp nhiều client nhưng vẫn chỉ chạy batch 1.
Lượt kiểm tra cuối cùng bật đồng thời model thật và server thật: **22/22
kiểm thử đạt**, không skip, trong 101.080 s. Bao gồm audio preprocessing,
scheduler, bốn phút silence, speech xuyên chunk, batch 2/4 với các phiên
join lệch nhau, realtime WebSocket, reconnect, giới hạn phiên, cấu hình
sai và NaN ở một client không làm hỏng client khác. Browser Chrome cũng
đã kiểm tra lại Start → AudioWorklet → transcript → Stop → Start mới,
không có JavaScript error. Log đầy đủ ở `results/final-tests.log`.

`queue_wait_ms` đo enqueue → dispatch; `processing_ms` đo cả lượt worker
(có DSP và có thể vài nhóm chunk), không phải GPU thuần. `inference_ms` là
wall time đồng bộ của một model call; `gpu_ms` dùng CUDA events. Hai giá
trị cùng một batch được đính kèm mỗi item để phản ánh độ trễ item trải qua,
nhưng tổng GPU time trong `/health` chỉ cộng mỗi model call **một lần**.
CUDA event elapsed bao gồm khoảng trống điều phối trên CUDA timeline;
không phải phép cộng thời gian từng kernel từ profiler. Chỉ reset counters
bằng `POST /metrics/reset` khi mọi phiên đã kết thúc.

```bash
python -m unittest discover -s tests -p test_scheduler.py -v
# app.py phải chạy ở terminal khác, và đã tải results/jfk.flac.
STT_TEST_MODEL=1 STT_TEST_SERVER=1 python -m unittest discover -s tests -v
```

## Nguồn API và giới hạn

- [Checkpoint tiếng Anh và hướng dẫn chính thức](https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_streaming_multi)
- [Tài liệu mô hình NeMo](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/models.html)
- [Hướng dẫn cài NeMo](https://docs.nvidia.com/nemo-framework/user-guide/25.04/installation.html)
- [API hybrid RNN-T/CTC theo tag 2.5.3](https://github.com/NVIDIA-NeMo/NeMo/blob/v2.5.3/nemo/collections/asr/models/hybrid_rnnt_ctc_models.py)
- [Ví dụ cache-aware streaming chính thức](https://github.com/NVIDIA-NeMo/NeMo/blob/v2.5.3/examples/asr/asr_cache_aware_streaming/speech_to_text_cache_aware_streaming_infer.py)

API đã đối chiếu gồm `ASRModel.from_pretrained()`,
`change_decoding_strategy(decoder_type="rnnt")` và
`transcribe(audio=[...], return_hypotheses=True)`. Không dùng decoder CTC.
Kiểm thử tiền xử lý không thay thế kiểm thử model thật. Không có số liệu
benchmark nào được tự tạo. Chưa cấu hình GitHub remote; chỉ commit nội bộ
khi kiểm thử tương ứng đạt.

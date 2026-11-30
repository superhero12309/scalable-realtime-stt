# Scalable Concurrent Real-Time Speech-to-Text

Dự án dùng NVIDIA NeMo FastConformer + RNN-T, ưu tiên kiểm chứng từng giai
đoạn trên RTX 4060 Laptop 8 GB. Checkpoint mặc định nhận dạng **tiếng Anh**;
không tuyên bố hỗ trợ tiếng Việt. Tài liệu này viết bằng tiếng Việt.

Đã kiểm chứng Phase 0, native cache-aware streaming, các phiên độc lập và
**true GPU batching** dùng chung một model. Đang bổ sung benchmark scalability.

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
2. Phase 2: tách buffer/cache/hypothesis cho từng phiên, dùng chung model,
   worker GPU tuần tự; kiểm thử lần lượt hai rồi bốn người dùng.
3. Phase 3 (đã đạt): scheduler công bằng, hàng đợi có giới hạn và true
   dynamic batching đã kiểm tra với hai/bốn trạng thái trong một model call.
4. Phase 4: client phát âm thanh theo thời gian thực; tăng 1/2/4/8/16/32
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

Chưa có lệnh benchmark nhiều phiên ở Phase 1; không suy ra streaming latency
hay khả năng phục vụ nhiều người dùng từ bảng nhận dạng tệp phía trên.

## Nguồn API và giới hạn

Mỗi phiên chờ kết quả trước khi gửi tác vụ kế tiếp vào scheduler; tác vụ mới
vào cuối hàng đợi nên không thể chen lên trước các phiên đang chờ. Mỗi
per-user queue chứa tối đa một tác vụ. Scheduler đợi tối đa 30 ms tính từ
tác vụ đầu tiên, hoặc dispatch khi đủ bốn phiên. Giới hạn này chỉ là thời
gian gom batch, không phải cam kết tổng queue wait khi GPU đang bận.
Scheduler có giới hạn pending, hủy tác vụ trong queue khi client ngắt và
truyền lỗi worker về client. Năm unit test không tải model đã đạt trên cả
Python Windows và WSL2, gồm lỗi worker và tiếp tục giải phóng phiên.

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
độc lập, gồm silence và các tệp kết thúc khác thời điểm. Cache storage của
các phiên khác nhau; model-call count ít hơn tổng chunk count, batch size
thật có giá trị 2/4. `GET /health` công bố histogram batch thực để kiểm tra
trường hợp nhiều client nhưng vẫn chỉ chạy batch 1.
Regression qua server ở chế độ batching cũng đã đạt: 14 kiểm thử
audio/scheduler/network, năm kiểm thử GPU riêng được báo skipped trong lượt
này. Lượt GPU riêng đạt 14 kiểm thử audio/scheduler/model; năm kiểm thử
network được báo skipped. Không có kiểm thử thất bại bị ẩn.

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
```

- [Checkpoint tiếng Anh và hướng dẫn chính thức](https://huggingface.co/nvidia/stt_en_fastconformer_hybrid_large_streaming_multi)
- [Tài liệu mô hình NeMo](https://docs.nvidia.com/nemo-framework/user-guide/latest/nemotoolkit/asr/models.html)
- [Hướng dẫn cài NeMo](https://docs.nvidia.com/nemo-framework/user-guide/25.04/installation.html)
- [API hybrid RNN-T/CTC theo tag 2.5.3](https://github.com/NVIDIA-NeMo/NeMo/blob/v2.5.3/nemo/collections/asr/models/hybrid_rnnt_ctc_models.py)

API đã đối chiếu gồm `ASRModel.from_pretrained()`,
`change_decoding_strategy(decoder_type="rnnt")` và
`transcribe(audio=[...], return_hypotheses=True)`. Không dùng decoder CTC.
Kiểm thử tiền xử lý không thay thế kiểm thử model thật. Không có số liệu
benchmark nào được tự tạo. Chưa cấu hình GitHub remote; chỉ commit nội bộ
khi kiểm thử tương ứng đạt.

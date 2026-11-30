# Live Speech-to-Text đa ngôn ngữ và dịch song song

Ứng dụng dùng **NVIDIA Nemotron 3.5 ASR Streaming 0.6B**, kiến trúc
cache-aware FastConformer + RNN-T. Giao diện hiện cho chọn 28 ngôn ngữ,
trong đó có Việt, Anh, Trung, Nhật, Hàn, Pháp, Đức và Tây Ban Nha.
Chọn đúng ngôn ngữ nói trước khi Start. Chưa hỗ trợ tự động phát hiện hoặc
đổi ngôn ngữ nguồn giữa một phiên.

Tùy chọn **Bật dịch** dùng NLLB-200 distilled 600M để dịch văn bản song song.
Ngôn ngữ đích mặc định là **English**, có thể đổi. Tắt dịch thì không tạo
lượt dịch mới; lượt CPU đang chạy có thể hoàn tất nhưng không hiển thị.
Bản gốc cập nhật độc lập; bản dịch có thể chậm hơn bản gốc.

```text
Microphone / tab → AudioWorklet PCM → WebSocket → resample liên tục
  → features có overlap → encoder cache + RNN-T hypothesis → bản gốc
                                                        ↓ khi bật dịch
                                         worker CPU NLLB → bản dịch
```

## Cài và chạy trên máy này

Dùng Ubuntu WSL2. Môi trường mới là `~/.venvs/scalable-stt-multilingual`;
môi trường tiếng Anh cũ `~/.venvs/scalable-stt` vẫn được giữ nguyên.
Từ PowerShell vào Ubuntu bằng `wsl -d Ubuntu`, sau đó:

```bash
cd '/mnt/d/CS232 - Concurrent Speech-to-text/scalable reatime_demo'
source ~/.venvs/scalable-stt-multilingual/bin/activate
python app.py
```

Mở **http://localhost:8000**. Nếu server đã chạy thì chỉ cần tải lại trang.
Chọn **Ngôn ngữ nói**, nhấn **Start Microphone** hoặc **Share Tab Audio**.
Muốn dịch, tích **Bật dịch** và chọn **Dịch sang**. Có thể bật/tắt dịch và
đổi đích ngay trong lúc thu. Khi Stop, bản gốc được gửi trước, sau đó chờ
bản dịch cuối tối đa 30 giây rồi đóng phiên.

Chia sẻ tab: dùng Chrome/Edge, chọn một tab đang phát audio và bật **Share
tab audio** trong hộp chọn. Trình duyệt phải cấp audio track. Không có
chức năng tải video YouTube. Microphone/AudioWorklet cần localhost hoặc HTTPS.
Quyền microphone vật lý và lựa chọn tab cần kiểm tra trên trình duyệt của bạn.

Để cài từ đầu trong Ubuntu Python 3.12:

```bash
sudo apt-get update
sudo apt-get install -y python3-venv python3-dev build-essential libsndfile1 ffmpeg
python3 -m venv ~/.venvs/scalable-stt-multilingual
source ~/.venvs/scalable-stt-multilingual/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.7.1 torchaudio==2.7.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
python -m pip check
python asr.py --check-env
python app.py
```

NeMo **3.0.0** bổ sung model RNNT có language prompt; model mới không dùng
được nguyên API hybrid của bản cũ. PyTorch 2.7.1 CUDA 12.8 vẫn được giữ.
Lần đầu tải weights cần Internet; sau khi cache đầy đủ, ASR và dịch chạy
cục bộ, không gửi audio hoặc transcript tới dịch vụ dịch bên ngoài.
NLLB chỉ nạp khi thực sự cần dịch giữa hai ngôn ngữ khác nhau, một lần mỗi
server. Model dịch chạy CPU để dành VRAM và hàng đợi GPU cho ASR.

## Cấu hình

Đặt biến môi trường trước `python app.py`, chạy đúng **một process**;
không dùng nhiều Uvicorn workers vì sẽ nhân bản model.

| Biến | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `STT_MODEL` | `nvidia/nemotron-3.5-asr-streaming-0.6b` | Checkpoint ASR |
| `STT_DEVICE` | `auto` | CUDA nếu có, hoặc CPU |
| `STT_LOOKAHEAD` | `3` với model mới | Right context; checkpoint được train với 0/3/6/13 |
| `STT_CPU_THREADS` | `4` | Số thread PyTorch CPU |
| `STT_MAX_SESSIONS` | `4` | Giới hạn phiên độc lập |
| `STT_BATCHING` | `1` | `0`: baseline tuần tự, `1`: batching thật |
| `STT_MAX_BATCH_SIZE` | `4` | Số phiên tối đa trong lượt scheduler |
| `STT_MAX_WAIT_MS` | `30` | Deadline gom batch; không phải tổng latency |
| `STT_TRANSLATION_MODEL` | `facebook/nllb-200-distilled-600M` | Model dịch |
| `STT_TRANSLATION_INTERVAL` | `2` | Khoảng cách tối thiểu giữa các lượt dịch mỗi phiên (s) |
| `STT_MAX_FRAME_SECONDS` | `0.5` | Giới hạn gói PCM |
| `STT_IDLE_TIMEOUT` | `120` | Ngắt phiên không gửi dữ liệu (s) |
| `STT_HOST` / `STT_PORT` | `127.0.0.1` / `8000` | Địa chỉ server |

Model mới mặc định dùng chunk 320 ms, left context 56. Dù model card liệt
kê right context 1, config checkpoint thực tế không liệt kê nó trong các
lookahead đã train; ứng dụng chọn 3 thay vì tự giả định tương thích.
Model tiếng Anh cũ có thể chọn bằng `STT_MODEL`; khi đó chỉ có nguồn English.

## Cache, scheduler và bản dịch

Mỗi WebSocket có UUID và `StreamState` riêng: waveform/features, encoder
attention/convolution caches, RNN-T hypothesis và ngôn ngữ nguồn. Model ASR
nạp một lần, các phiên không dùng chung cache. AudioWorklet gửi mono float32
80 ms, sample rate thực được báo cho server; server cũng nhận stereo.
Resampler soxr giữ state qua gói. Cửa sổ STFT giữ overlap và ngữ cảnh
preemphasis; không tính lại toàn bộ audio và không reset cache theo chu kỳ.

Scheduler FIFO giữ tối đa một tác vụ đang chờ mỗi phiên. Batch chỉ gồm
các chunk tương thích về first/final flags **và ngôn ngữ nguồn**. Prompt
của NeMo là model-global, nên không được ghép hai ngôn ngữ khác nhau vào
một model call. Các nhóm được xử lý trên cùng worker GPU, thay prompt trước
model call. Cache tensors được pack/split trên batch axis; encoder và
RNN-T thực sự chạy một lần trên tensor batch mỗi nhóm.

WebSocket transport giới hạn tám gói, mỗi gói tối đa 1 MiB và tối đa 0.5 s
ở ứng dụng. Browser dừng khi pending send vượt khoảng hai giây. Client
không nhận kết quả trong năm giây bị ngắt. Không âm thầm bỏ audio. Khi
ngắt kết nối, hủy việc trong queue và xóa tham chiếu phiên; PyTorch có thể
giữ reserved memory để tái sử dụng.

Dịch dùng worker CPU riêng. Mỗi phiên chỉ giữ snapshot mới nhất và một
lượt dịch đang chờ; partial dồn lại được gộp. Những câu đã dịch không đổi
được tái sử dụng, phần đuôi đang nói được dịch lại. Mỗi input chia thành
đoạn tối đa 300 ký tự và kiểm tra giới hạn 512 tokens. Chuyển đích hoặc tắt
dịch làm mất hiệu lực kết quả đang xử lý theo cấu hình cũ. Nếu dịch lỗi
hoặc timeout, bản gốc vẫn được giữ. Transcript và cache câu dịch tăng theo
số từ của phiên; audio/feature buffers vẫn có giới hạn.

Mỗi lần Start/Stop là một final segment. Chưa có VAD/tách câu theo khoảng
lặng, diarization, dịch giọng nói đầu ra, database, authentication hoặc cloud.

## Trách nhiệm các file

| File | Trách nhiệm |
| --- | --- |
| `asr.py` | Nạp NeMo, resample/features, cache, language prompt, inference/batching |
| `app.py` | FastAPI, WebSocket, phiên, giao thức tùy chọn dịch |
| `scheduler.py` | Queue có giới hạn, FIFO, deadline, backpressure |
| `translation.py` | Danh sách locale, NLLB CPU và coalescing/revision bản dịch |
| `static/index.html` | Giao diện, chọn ngôn ngữ, capture controls, hai cột văn bản |
| `static/worklet.js` | Thu PCM, gộp kênh, flush khi dừng |
| `benchmark.py` | Client phát audio ở tốc độ thật và xuất số đo JSON/Markdown |
| `tests/` | Audio, scheduler, streaming GPU, WebSocket và worker dịch |

## Kiểm thử và benchmark

```bash
python -m unittest discover -s tests -v
# Bật model thật và app.py ở terminal khác; cần results/jfk.flac.
STT_TEST_MODEL=1 STT_TEST_SERVER=1 STT_TEST_TRANSLATION=1 python -m unittest discover -s tests -v
# File inference với language prompt:
python asr.py /path/to/vietnamese.wav --language vi-VN --device cuda --warmup
```

Kiểm chứng bản đa ngôn ngữ ngày 01/12/2026:

- 24 kiểm thử audio/scheduler/logic dịch/API đạt trong lượt bật server và
  NLLB thật; năm kiểm thử GPU được báo skip trong lượt này. Log:
  `results/multilingual-api-tests.log`.
- Năm kiểm thử GPU đã được xác minh: features so với xử lý liên tục,
  silence/repeated sessions, speech xuyên chunk, batch 2/4 so với độc lập,
  và bốn phút audio có buffer giới hạn. Test cuối ban đầu còn giả định
  chunk đầu sẵn sàng sau 100 ms từ model cũ; đã sửa để chấp nhận giai đoạn
  gom chunk 320 ms và chạy lại đạt. Log: `results/multilingual-tests.log`
  và `results/multilingual-long-test.log`.
- Hai phiên thật đồng thời: JFK English → bản dịch Việt và FLEURS Việt →
  bản dịch English; cả hai giữ đúng session/language, nhận đủ original/final
  và translation, không lỗi. Dữ liệu: `results/live-multilingual.json`.
- Chrome với microphone giả lập bằng audio mẫu đã kiểm tra bật dịch,
  đổi đích, tắt dịch mà ASR vẫn cập nhật, Stop/final; không JavaScript error.
  Ảnh: `results/browser-multilingual.png`.
- CLI nhận dạng file Việt 14.940 s bằng CUDA đạt; thời gian đo 1.404 s,
  RTF 0.0940, chưa warmup, không gồm nạp model/chuẩn hóa file. NeMo 3.0
  yêu cầu language trong manifest Lhotse; CLI đã tạo manifest tạm với
  `lang` và `prompt_mode=langID` để không chọn prompt ngẫu nhiên. Báo cáo:
  `results/multilingual-file.json`. Đây không phải latency streaming.
- `pip check` không báo dependency lỗi. Chưa đánh giá WER hoặc tốc độ dịch
  của toàn bộ 28 ngôn ngữ.

Các test mặc định báo skip rõ ràng cho nhóm cần model/server; fake worker
chỉ kiểm tra scheduler/logic dịch, không được dùng làm bằng chứng ASR/MT thật.
Mẫu JFK để tái tạo test English:

```bash
mkdir -p results
curl -L https://raw.githubusercontent.com/openai/whisper/main/tests/jfk.flac -o results/jfk.flac
```

Đo lại concurrency cho model mới thay vì tái sử dụng số liệu English cũ:

```bash
# Terminal server, dừng server cũ trước:
STT_BATCHING=1 STT_MAX_SESSIONS=32 python app.py
# Terminal client:
python benchmark.py results/jfk.flac --output results/benchmark-multilingual.json
# Chạy dài hơn:
python benchmark.py results/jfk.flac --users 1 2 4 --repeat 6 --output results/benchmark-multilingual-long.json
```

Benchmark mặc định không bật dịch và dùng nguồn English. Đổi `STT_BATCHING=0`
để so với baseline. Tự dừng tăng tải nếu P95 audio-watermark → update vượt
1000 ms, lỗi phiên hoặc peak reserved memory vượt 90% VRAM. `gpu_ms` là
CUDA-event elapsed, `inference_ms` là model wall time; tổng GPU time cộng
mỗi model call một lần. Queue/processing mean/P95, throughput, RTF, active
count, memory allocator, lỗi và Jain fairness đều lưu từ số đo thật.
Không dùng chúng làm word-level latency hoặc benchmark WER.

Các kết quả trước khi nâng cấp dưới đây dùng **FastConformer English 114M,
NeMo 2.5.3**, không đại diện model đa ngôn ngữ 600M hoặc khi bật dịch:

| Cấu hình cũ | Users | Transcript P95 ms | Audio s/wall s | Peak allocated MiB |
| --- | ---: | ---: | ---: | ---: |
| Tuần tự | 8 | 6717.5 | 4.83 | 520.6 |
| Batch 4 | 8 | 153.5 | 7.90 | 596.0 |
| Batch 4 | 16 | 603.2 | 15.02 | 616.8 |
| Batch 4 | 32 | 11220.2 | 15.34 | 658.5 |
| Batch 4, audio 66 s/user | 4 | 148.9 | 4.00 | 585.6 |

Raw reports cũ được giữ ở `results/benchmark-*.json`. Không tuyên bố tốc độ
hoặc số user của model mới bằng những con số này.

## Nguồn và giới hạn chất lượng

- [Nemotron 3.5 ASR: ngôn ngữ, cache-aware streaming, prompt và model card](https://huggingface.co/nvidia/nemotron-3.5-asr-streaming-0.6b)
- [API prompt NeMo 3.0](https://github.com/NVIDIA-NeMo/NeMo/blob/v3.0.0/nemo/collections/asr/parts/mixins/mixins.py)
- [NLLB-200 distilled 600M](https://huggingface.co/facebook/nllb-200-distilled-600M): model nghiên cứu, license CC-BY-NC-4.0; phù hợp phạm vi đồ án phi thương mại.
- [Google FLEURS](https://huggingface.co/datasets/google/fleurs): nguồn mẫu tiếng Việt đã thử.

Danh sách UI dựa trên nhóm transcription-ready/broad-coverage của model,
không mở các ngôn ngữ chỉ adaptation-ready. Chưa kiểm tra WER của toàn bộ
28 ngôn ngữ. Thử nghiệm thực tế Anh/Việt có bản chép lời và bản dịch, nhưng
vẫn có từ nhận dạng sai và bản dịch sai theo. Nhạc/nhiễu, giọng nhỏ và việc
nói trộn ngôn ngữ có thể giảm chất lượng. Chưa thêm tự động tăng gain.
Dịch CPU có thể chậm khi nhiều người cùng bật, đặc biệt lúc nạp model lần
đầu. Các model đều FP32, chưa đánh giá mixed precision cho cấu hình mới.

GitHub remote chưa được cấu hình; commit được giữ cục bộ, không force-push.

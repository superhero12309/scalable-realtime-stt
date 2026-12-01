# Live Speech-to-Text đa ngôn ngữ và dịch song song

Ứng dụng dùng **NVIDIA Nemotron 3.5 ASR Streaming 0.6B**, kiến trúc
cache-aware FastConformer + RNN-T. Giao diện hiện cho chọn 28 ngôn ngữ,
trong đó có Việt, Anh, Trung, Nhật, Hàn, Pháp, Đức và Tây Ban Nha.
Mặc định **Tự phát hiện**: ưu tiên tag ngôn ngữ của ASR; nếu thiếu tag lúc
đang chạy, dùng bộ nhận diện văn bản langid dự phòng trên CPU khi đoạn đã đủ dài. Ứng dụng
hiển thị kết quả và dùng ngôn ngữ đó cho phần dịch. Có thể chọn nguồn thủ công khi
auto chưa nhận ra hoặc nhận sai. Chế độ này có trên cả live và video/audio.

Tùy chọn **Bật dịch** dùng NLLB-200 distilled 600M để dịch văn bản song song.
Ngôn ngữ đích mặc định là **English**, có thể đổi. Tắt dịch thì không tạo
lượt dịch mới; lượt suy luận đang chạy có thể hoàn tất nhưng không hiển thị.
Bản gốc cập nhật độc lập; bản dịch có thể chậm hơn bản gốc.
Bản dịch nhận partial transcript ngay khi đang thu, không chờ Stop hay
transcript hoàn tất. Ngay cả khi chọn auto và ASR chưa phát tag, app có thể
nhận diện nguồn từ đoạn đang nói để bắt đầu dịch. Chọn sẵn nguồn giúp dịch
khởi động sớm hơn với câu ngắn.

Video upload/URL cũng chạy ASR và dịch song song, trả các cập nhật bản dịch
trong cùng luồng tiến độ. Clip ngắn được ASR xử lý nhanh có thể chép lời
xong trước khi worker dịch kịp trả bản dịch đầu tiên. Đây là hai worker chạy đồng
thời, không bảo đảm bản dịch xuất hiện đúng cùng mili giây với mỗi từ.
Test thật kiểm tra rõ bản dịch tới **trước khi gửi Stop**. Chrome cũng đã
xác minh điều này (`results/browser-live-parallel.png`). Số đo tải mới nằm
ở phần benchmark bên dưới; không coi interval 0.75 s là cam kết latency.
Chọn nguồn sẵn giúp tránh chờ nhận diện auto. Model dịch CPU có thể chậm
khi câu dài hoặc nhiều phiên; có thể chọn GPU FP16 khi còn đủ VRAM.

File video/audio được nhận dạng bằng các cửa sổ tối đa 12 giây, chồng 2 giây
để giữ lời ở điểm nối. Mỗi cửa sổ có cache native riêng, vẫn dùng chung model
và fair scheduler; ghép phần đuôi/đầu bằng các từ trùng nhau. Cách này tránh
trường hợp RNNT ngừng sinh chữ khi giữ ngữ cảnh dài trên lời nói liên tục.
Tiến độ luôn tính trên thời lượng gốc, không cộng phần chồng. Phiên microphone
và tab live vẫn giữ cache liên tục, không áp dụng cửa sổ file. Việc ghép theo
từ có thể còn lặp hoặc sai từ ở biên nếu model nhận dạng hai lượt khác nhau.

```text
Microphone / tab → AudioWorklet PCM → WebSocket → resample liên tục
  → features có overlap → encoder cache + RNN-T hypothesis → bản gốc
                                                        ↓ khi bật dịch
                                  worker NLLB (GPU/CPU) → bản dịch

Upload / URL file / YouTube → FFmpeg mono 16 kHz → cùng scheduler và model ASR
                                      → transcript → tải .txt / tùy chọn dịch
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

## Tạo script / bản chép lời cho video

1. Chọn **Tự phát hiện** (mặc định), hoặc chỉ định ngôn ngữ nói. Nếu muốn
   bản dịch, tích **Bật dịch** và chọn đích; mặc định là English.
2. Trong mục **Tạo transcript cho video / audio**, chọn file hoặc dán
   **link YouTube công khai hoặc URL HTTP(S) tới MP4/audio**.
3. Nhấn **Tạo transcript**. App hiện tiến độ tách âm thanh và nhận dạng,
   ngôn ngữ model nhận ra, rồi trả bản chép lời đầy đủ.
4. Nhấn **Tải transcript .txt**; nếu bật dịch, có thêm bản dịch và nút tải
   bản dịch. Có thể nhấn **Hủy xử lý** để ngắt tác vụ.

Hỗ trợ các container phổ biến như MP4/M4A, WebM/MKV, AVI, MP3, WAV, FLAC,
OGG/AAC qua FFmpeg. Video phải có audio track. Hỗ trợ link một video
YouTube (`watch`, `youtu.be`, `shorts`, `embed`) và URL file công khai.
Không hỗ trợ trang Facebook/nền tảng khác, playlist, livestream đang phát,
nội dung yêu cầu đăng nhập hoặc DRM. Link có `t=131s` vẫn xử lý **toàn bộ
video**, không cắt từ giây 131. Bộ lấy link yt-dlp ưu tiên lấy audio, tôn trọng
thời điểm CDN cho phép tải (có thể chờ khoảng 15 giây), tải theo byte range
để tránh giới hạn tốc độ tải nguyên file. Không tự đọc cookie trình duyệt.
Nếu YouTube chặn IP hoặc thay đổi giao thức, app báo lỗi; vẫn có thể upload.
Địa chỉ localhost/mạng nội bộ và redirect tới chúng bị từ chối.

Mặc định tối đa **500 MB, 60 phút**, hai video đang xử lý mỗi server. Phiên
video dùng chung giới hạn `STT_MAX_SESSIONS` với live. Các phiên live khác
vẫn dùng scheduler chung. File gốc/audio tạm được xóa khi hoàn tất, lỗi hoặc
hủy; transcript `.txt` được tạo trong browser, không lưu vào database.

API trả NDJSON theo tiến độ; ví dụ chạy được với mẫu audio công khai:

```bash
curl -N -F 'url=https://raw.githubusercontent.com/openai/whisper/main/tests/jfk.flac' -F language=auto http://localhost:8000/media/transcribe
curl -N -F 'file=@/path/to/video.mp4' -F language=auto -F translate=true -F target_language=en-US http://localhost:8000/media/transcribe
```

Auto ưu tiên tag do Nemotron sinh. Khi thiếu tag trong lúc dịch live, langid
phân loại đoạn văn bản đầu (tối đa 2000 ký tự), yêu cầu tối thiểu 40 chữ
cái và normalized score >=0.95. Đây là điểm của classifier văn bản, không
phải độ tin cậy âm thanh đã hiệu chỉnh; không hiển thị thành phần trăm
chính xác. Giao diện ghi rõ khi nhận diện dựa trên văn bản. Tag hợp lệ đầu
tiên được giữ làm nguồn; có thể cần nghe hết một câu. Im lặng/đoạn quá ngắn
hoặc ngôn ngữ ngoài danh sách vẫn có thể chưa xác định được.
Khi chưa biết nguồn, dịch sẽ chờ và báo rõ nếu vẫn chưa xác định lúc kết
thúc, nhưng bản gốc vẫn được trả. Chưa bảo đảm dịch đúng video nói trộn
nhiều ngôn ngữ; có thể chọn nguồn thủ công để xử lý một ngôn ngữ chính.

Chia sẻ tab: dùng Chrome/Edge, chọn một tab đang phát audio và bật **Share
tab audio** trong hộp chọn. Trình duyệt phải cấp audio track. Dán link YouTube
ở mục xử lý video không cần chia sẻ tab. Microphone/AudioWorklet cần localhost hoặc HTTPS.
Quyền microphone vật lý và lựa chọn tab cần kiểm tra trên trình duyệt của bạn.

Để cài từ đầu trong Ubuntu Python 3.12:

YouTube cần yt-dlp kèm EJS trong `requirements.txt` và runtime JavaScript.
Cài [Deno >=2.3](https://docs.deno.com/runtime/getting_started/installation/)
vào `~/.deno/bin/deno`, hoặc đặt `STT_YTDLP_JS_RUNTIME=node:/path/to/node`
với Node >=22 trong cùng Ubuntu. Xem [hướng dẫn EJS chính thức](https://github.com/yt-dlp/yt-dlp/wiki/EJS).
Máy hiện tại đã cài Deno 2.9.8 và yt-dlp 2026.11.23 trong môi trường đa ngôn ngữ.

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
server. Mặc định `auto` chọn CUDA nếu lúc nạp còn ít nhất 3 GiB VRAM trống,
nếu không dùng CPU. `STT_TRANSLATION_DEVICE=cuda` dùng FP16; `cpu` dùng FP32.
Hai model có worker riêng và dùng chung tài nguyên GPU khi chọn CUDA.

## Cấu hình

Đặt biến môi trường trước `python app.py`, chạy đúng **một process**;
không dùng nhiều Uvicorn workers vì sẽ nhân bản model.

| Biến | Mặc định | Ý nghĩa |
| --- | --- | --- |
| `STT_MODEL` | `nvidia/nemotron-3.5-asr-streaming-0.6b` | Checkpoint ASR |
| `STT_DEVICE` | `auto` | CUDA nếu có, hoặc CPU |
| `STT_LOOKAHEAD` | `3` với model mới | Right context; checkpoint được train với 0/3/6/13 |
| `STT_CPU_THREADS` | `4` | Số thread PyTorch CPU |
| `STT_MAX_SESSIONS` | `8` | Tổng phiên live + media; cấu hình thận trọng sau đo tải |
| `STT_MAX_MEDIA_JOBS` | `2` | Số video đang tải/giải mã/ASR/dịch cùng lúc, tính trong tổng phiên |
| `STT_BATCHING` | `1` | `0`: baseline tuần tự, `1`: batching thật |
| `STT_MAX_BATCH_SIZE` | `4` | Số phiên tối đa trong lượt scheduler |
| `STT_MAX_WAIT_MS` | `30` | Deadline gom batch; không phải tổng latency |
| `STT_TRANSLATION_MODEL` | `facebook/nllb-200-distilled-600M` | Model dịch |
| `STT_TRANSLATION_DEVICE` | `auto` | CUDA FP16 khi còn >=3 GiB VRAM trống lúc nạp; hoặc CPU FP32. Có thể ép `cpu`/`cuda` |
| `STT_TRANSLATION_INTERVAL` | `0.75` | Khoảng cách tối thiểu giữa các lượt dịch mỗi phiên (s), chưa gồm thời gian suy luận |
| `STT_MAX_FRAME_SECONDS` | `0.5` | Giới hạn gói PCM |
| `STT_IDLE_TIMEOUT` | `120` | Ngắt phiên không gửi dữ liệu (s) |
| `STT_HOST` / `STT_PORT` | `127.0.0.1` / `8000` | Địa chỉ server |
| `STT_MAX_MEDIA_MB` | `500` | Dung lượng tối đa file upload hoặc tải từ URL |
| `STT_MAX_MEDIA_SECONDS` | `3600` | Thời lượng audio/video tối đa |
| `STT_DOWNLOAD_TIMEOUT` | `180` | Timeout toàn bộ lượt tải URL (s) |
| `STT_DECODE_TIMEOUT` | `300` | Timeout FFmpeg (s) |
| `STT_FFMPEG` | `ffmpeg` | Đường dẫn executable nếu không nằm trong PATH |
| `STT_YTDLP_JS_RUNTIME` | `deno:~/.deno/bin/deno` (đường dẫn mở rộng) | JavaScript runtime cho yt-dlp; có thể dùng `node:/path/to/node` >=22 |
| `STT_LANGID_MIN_CHARS` | `40` | Số chữ cái tối thiểu cho text-language fallback |
| `STT_LANGID_MIN_PROB` | `0.95` | Ngưỡng score nội bộ của langid |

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
một model call khi chọn nguồn cụ thể. Các phiên `auto` dùng cùng prompt auto.
Các nhóm được xử lý trên cùng worker GPU, thay prompt trước
model call. Cache tensors được pack/split trên batch axis; encoder và
RNN-T thực sự chạy một lần trên tensor batch mỗi nhóm.

WebSocket transport giới hạn tám gói, mỗi gói tối đa 1 MiB và tối đa 0.5 s
ở ứng dụng. Browser dừng khi pending send vượt khoảng hai giây. Client
không nhận kết quả trong năm giây bị ngắt. Không âm thầm bỏ audio. Khi
ngắt kết nối, hủy việc trong queue và xóa tham chiếu phiên; PyTorch có thể
giữ reserved memory để tái sử dụng.

Dịch dùng worker riêng. Mỗi phiên chỉ giữ snapshot mới nhất và một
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
| `translation.py` | Locale/language-ID, NLLB GPU/CPU và coalescing/revision bản dịch |
| `media.py` | Giới hạn upload/download, URL công khai, FFmpeg và nhận dạng file qua scheduler |
| `static/index.html` | Giao diện, chọn ngôn ngữ, capture controls, hai cột văn bản |
| `static/worklet.js` | Thu PCM, gộp kênh, flush khi dừng |
| `benchmark.py` | Client phát audio ở tốc độ thật và xuất số đo JSON/Markdown |
| `tests/` | Audio, scheduler, streaming GPU, WebSocket và worker dịch |

## Kiểm thử và benchmark

```bash
python -m unittest discover -s tests -v
# Bật model thật và app.py ở terminal khác; cần results/jfk.flac.
STT_TEST_SERVER=1 STT_TEST_TRANSLATION=1 STT_TEST_MEDIA=1 python -m unittest discover -s tests -v
# Nhóm GPU nạp model riêng: dừng app.py trước để tránh giữ hai bản model trên GPU 8 GB.
STT_TEST_MODEL=1 python -m unittest discover -s tests -p test_streaming.py -v
# File inference với language prompt:
python asr.py /path/to/vietnamese.wav --language vi-VN --device cuda --warmup
```

Test media cần FFmpeg, mẫu JFK bên dưới và Internet cho test URL công khai.
Test tự tạo MP4 từ mẫu này trong thư mục tạm và kiểm tra thật bằng model.
Nhóm không có cờ môi trường tương ứng được báo skip rõ ràng.
Để kiểm tra riêng video tiếng Việt, cung cấp fixture có lời nói Việt:

```bash
STT_TEST_MEDIA=1 STT_VI_AUDIO=/path/to/vietnamese.wav python -m unittest discover -s tests -p test_media_api.py -k vietnamese -v
# Regression clip Shorts tiếng Việt ~57s bị đứng transcript sau ~18s:
STT_TEST_MEDIA=1 STT_SHORTS_AUDIO=/path/to/shorts.wav python -m unittest discover -s tests -p test_media_api.py -k continuous_vietnamese -v
```

Kiểm chứng tính năng auto/video ngày 01/12/2026:

- Sửa clip Shorts `t7Ipu6UAp_E`: audio đủ 56.912 giây nhưng nhận dạng liên tục
  chỉ sinh 315 ký tự rồi gần như đứng từ giây 18; nhận dạng cả file cũng có
  hiện tượng tương tự. Sau khi dùng cửa sổ file 12 giây chồng 2 giây, cả auto
  và chọn `vi-VN` trả 1172 ký tự, có lời nói tới cuối clip. Điểm ghép chỉ tìm
  trong vùng audio chồng để tránh xóa nhầm câu lặp. Test English lặp JFK hai
  lần qua điểm nối giữ đủ hai câu. Lượt cuối **56 test đạt, 5 test GPU riêng
  được skip** (`results/shorts-regression-final.log`). Chrome đã chạy lại đúng
  link Shorts, thấy đủ câu cuối và không JavaScript error; ảnh cục bộ:
  `results/browser-shorts-fixed.png`. Metadata trước/sau:
  [`benchmarks/2026-12-01-shorts-regression.json`](benchmarks/2026-12-01-shorts-regression.json).
- Lượt trước khi thêm cửa sổ file với `STT_TEST_SERVER=1 STT_TEST_TRANSLATION=1 STT_TEST_MEDIA=1`
  và fixture Việt: **52 test đạt, 5 test GPU nạp model riêng được skip**;
  log `results/youtube-scale-final-tests.log`. Bao gồm hai video và một phiên
  live chạy cùng model, giới hạn admission, hủy extractor, thời điểm CDN cho
  phép tải, ghép byte range và timeout của benchmark. Cấu hình `auto` đã chọn
  CUDA cho NLLB trên RTX 4060. Chrome kiểm tra lại upload/URL/TXT/hủy/live
  auto đạt, không JavaScript error. Số đo nhiều user nằm ở bảng bên dưới.
- Link YouTube người dùng cung cấp (`5MuIMqhT8DM&t=131s`) đã qua pipeline
  URL → tải audio → FFmpeg → streaming ASR dùng chung → transcript cuối.
  Xử lý toàn bộ 1158.223 giây, tự nhận `en-US` bằng tag ASR, tạo 14892 ký tự.
  Kết thúc giải phóng hết phiên, media slot và queue. Chỉ lưu metadata kiểm
  chứng trong [`benchmarks/2026-12-01-youtube.json`](benchmarks/2026-12-01-youtube.json);
  không đưa video, audio hoặc nội dung transcript kiểm thử lên GitHub.
- Model thật tự phát hiện đúng `en-US` với JFK và `vi-VN` với FLEURS; giữ
  cache liên tục. Kết quả: `results/auto-language.json`.
- Mẫu FLEURS sau khi nén AAC thành MP4 có một lượt ASR không phát tag dù
  transcript vẫn là tiếng Việt. Đã thêm text-language fallback để trường
  hợp này vẫn nhận ra nguồn và dịch; kết quả thiếu tag ban đầu được giữ
  ở `results/vi-video-missing-tag.log`. Sau sửa, test MP4 Việt → auto `vi-VN`
  → bản dịch English đã đạt; log `results/vi-video-regression.log`, kết quả
  thực `results/vi-video-result.json`.
- API thật đã qua upload MP4 → auto English → transcript/bản dịch Việt,
  URL audio công khai, file không audio, URL nội bộ, form sai, hủy và gửi
  lại. Các lượt lỗi/hủy đều giải phóng slot và queue.
- Unit test kiểm tra giới hạn body kể cả chunked, dung lượng tải URL,
  redirect tới host riêng, HTML, resample/downmix FFmpeg, file hỏng và quá
  thời lượng. Lỗi ổ đĩa cũng không giữ lại slot xử lý video.
- Chrome đã qua upload, URL, nội dung TXT tải xuống khớp transcript,
  hủy tác vụ, và microphone giả lập với auto English; không JavaScript
  error. Ảnh: `results/browser-media.png`. Kiểm tra thêm video Việt đã hiện
  đúng nhãn “Tiếng Việt (nhận diện từ văn bản)” và bản dịch English,
  không JavaScript error (`results/browser-vi-video.png`).
- Nhóm API/unit/live sau khi thêm fallback: 41 test đạt, năm test GPU
  nạp model riêng được báo skip trong lượt 46 test. Log:
  `results/video-final-tests-with-fallback.log`. Nhóm ổ đĩa/FFmpeg có tám
  test đạt (`results/media-unit-tests.log`). Test video Việt với fixture
  chạy riêng đã đạt; chưa kiểm thử auto của toàn bộ 28 ngôn ngữ.
- Log nhóm API/unit/live trước fallback: `results/video-final-tests.log`; kiểm tra ổ đĩa
  bổ sung: `results/media-unit-tests.log`. Các test GPU nạp model riêng
  không chạy lại trong lượt API này; auto thực đã kiểm tra riêng như trên.
  Lượt API chạy nhầm trước khi server ready có lỗi kết nối được giữ riêng
  ở `results/media-api-startup-retry.log`; lượt sau ready đã chạy lại.

Kiểm chứng bản đa ngôn ngữ trước khi thêm video (ngày 01/12/2026):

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
# Đo cả dịch English → Vietnamese, tách số đo bản dịch và ASR:
python benchmark.py results/jfk.flac --users 1 2 4 8 --repeat 3 --language en-US --translate --target-language vi-VN --output results/benchmark-translation.json
```

Benchmark mặc định không bật dịch và dùng nguồn English. Đổi `STT_BATCHING=0`
để so với baseline. Tự dừng tăng tải nếu P95 audio-watermark → update vượt
1000 ms, lỗi phiên hoặc peak reserved memory vượt 90% VRAM. `gpu_ms` là
CUDA-event elapsed, `inference_ms` là model wall time; tổng GPU time cộng
mỗi model call một lần. Queue/processing mean/P95, throughput, RTF, active
count, memory allocator, lỗi và Jain fairness đều lưu từ số đo thật.
Không dùng chúng làm word-level latency hoặc benchmark WER.

Kết quả mới ngày 01/12/2026 trên RTX 4060 Laptop 8 GB, model Nemotron
600M, FP32, batch tối đa 4, audio English JFK lặp lại, gửi đúng tốc độ thật:

| Users | Audio/user | Transcript P95 ms | Audio s/wall s | Peak allocated MiB | Lỗi |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | 33 s | 209.1 | 0.99 | 2533.6 | 0 |
| 2 | 33 s | 228.4 | 1.99 | 2597.5 | 0 |
| 4 | 33 s | 186.8 | 3.98 | 2662.4 | 0 |
| 8 | 66 s | 218.3 | 7.98 | 2684.3 | 0 |
| 16 | 66 s | 300.3 | 15.93 | 2734.5 | 0 |
| 32 | 66 s | 21853.4 | 20.92 | 2833.0 | 32 kết nối timeout |

Mức 32 quá tải, đã dừng và khởi động lại server sau stress test. Mặc định
chọn **8 phiên tổng**, trong đó tối đa **2 video**. Có thể thử 16 bằng cấu
hình trên máy này cho ASR cùng ngôn ngữ, nhưng không suy ra tốc độ dịch hoặc
audio nhiều ngôn ngữ trộn từ số đo đó. Các phiên khác ngôn ngữ được chia
nhóm prompt nên hiệu quả batch có thể giảm. Clip lặp lại không đại diện mọi
độ dài/nội dung; chưa phải cam kết tải production. Lượt đo ngắn ban đầu
dừng sau 16 do kiểm tra cleanup quá sớm; bộ đo đã sửa để chờ tối đa 5 giây
sau close handshake, và lượt 66 giây xác nhận 8/16 giải phóng đầy đủ.

`/health` có `active_sessions`, `max_sessions`, `active_media_jobs`,
`max_media_jobs`, queue và VRAM. Khi đủ chỗ, media trả HTTP 503 kèm
`Retry-After: 5`; không tạo thêm file tạm hoặc đợi trong hàng đợi vô hạn.
Để người khác trong LAN truy cập, đặt `STT_HOST=0.0.0.0` trước khi chạy rồi
dùng IP của máy chủ; môi trường WSL cần cấu hình mạng/firewall tương ứng.
Khi triển khai qua reverse proxy, bật WebSocket upgrade và tắt response
buffering cho NDJSON. Giữ một ASR process/GPU; không tăng Uvicorn workers
trên cùng GPU. Muốn vượt sức một GPU cần thêm GPU/replica, cân bằng kết nối
WebSocket và giới hạn admission theo từng replica.

Đo **ASR + dịch English → Vietnamese** cùng GPU, audio 33 s/user:

| Users | Transcript P95 ms | Dịch đầu P95 từ Start | Dịch cuối sau hết audio P95 | Peak allocated MiB | Lỗi |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1, cold MT | 298.6 | 8.19 s | 0.80 s | 3725.5 | 0 |
| 4, warm MT | 185.2 | 1.75 s | 2.67 s | 3827.7 | 0 |
| 8, warm MT | 283.4 | 2.25 s | 6.62 s | 3852.7 | 0 |

Tất cả client ở ba mức nhận bản dịch trước Stop. Bảng dùng nguồn chọn sẵn
English; auto cần thêm thời gian nhận diện nguồn. Thời gian dịch đầu tính
từ Start, gồm cả chờ người dùng nói đủ nội dung; không phải thời gian model
dịch một câu. Khi dịch trên GPU chung, CUDA-event trong lượt ASR không phải
tổng compute của cả hai model. CPU FP32 đạt 4 client ở mẫu này nhưng mức
8 hết thời gian chờ bản dịch cuối; không dùng số tải ASR để khẳng định tải MT.
Bộ đo đã sửa lỗi bỏ sót `TimeoutError` có chuỗi rỗng, có test hồi quy riêng.

Báo cáo tóm tắt có thể xem trong [`benchmarks/`](benchmarks/README.md), gồm
cả lượt quá tải và CPU; chỉ bỏ danh sách timing từng update và nội dung
transcript. Báo cáo chi tiết gốc và log giữ ở `results/` cục bộ.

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
- [langid.py](https://github.com/saffsd/langid.py): bộ nhận diện ngôn ngữ văn bản cục bộ, dùng dự phòng khi ASR chưa phát tag.
- [Google FLEURS](https://huggingface.co/datasets/google/fleurs): nguồn mẫu tiếng Việt đã thử.

Danh sách UI dựa trên nhóm transcription-ready/broad-coverage của model,
không mở các ngôn ngữ chỉ adaptation-ready. Chưa kiểm tra WER của toàn bộ
28 ngôn ngữ. Thử nghiệm thực tế Anh/Việt có bản chép lời và bản dịch, nhưng
vẫn có từ nhận dạng sai và bản dịch sai theo. Nhạc/nhiễu, giọng nhỏ và việc
nói trộn ngôn ngữ có thể giảm chất lượng. Chưa thêm tự động tăng gain.
Dịch CPU có thể chậm khi nhiều người cùng bật, đặc biệt lúc nạp model lần
đầu. Các model đều FP32, chưa đánh giá mixed precision cho cấu hình mới.

GitHub remote chưa được cấu hình; commit được giữ cục bộ, không force-push.

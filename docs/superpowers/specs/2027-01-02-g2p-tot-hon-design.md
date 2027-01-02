# Thiết kế: G2P tiếng Việt tốt hơn sea-g2p

Ngày: 2027-01-02
Trạng thái: đã duyệt (2027-01-02). Thay cho mục 5.3 và mục 6.1 của `2026-12-31-vieneu-tts-go-design.md`.

Số đo nằm ở phụ lục cuối file.

## 1. Vì sao làm

Yêu cầu của bạn: "Tôi muốn phải tốt hơn sea-g2p về mọi mặt".

Thiết kế cũ đòi kết quả giống hệt sea-g2p 0.13.1. Làm đúng thì nhiều nhất là bằng, kể cả bằng ở chỗ sai. Thiết kế này đổi đích: bằng ở chỗ sea-g2p đã đúng, hơn ở chỗ nó sai, và có bảng điểm để biết chắc.

## 2. Mục tiêu và ngoài mục tiêu

**Mục tiêu**
- Mọi dòng trong bảng điểm không thấp hơn sea-g2p 0.13.1 và bản mới nhất. Đích của từng dòng ghi ở phụ lục.
- Hai dòng bản Go đang kém phải vượt lên: bộ nhớ và tính năng.
- Mọi dữ liệu kèm theo đều có nguồn ghi tên và cho dùng thương mại.
- Vẫn thuần Go, chỉ dùng thư viện chuẩn, `CGO_ENABLED=0`.

**Ngoài mục tiêu**
- Tiếng Thái, tiếng Indonesia.
- Đổi bảng âm. Model VieNeu được dạy bằng đúng bộ ký hiệu của sea-g2p, nên chỉ được chọn từ nào, đọc theo mục nào, không được đặt ký hiệu mới.
- Dùng model ngôn ngữ để đoán ngữ cảnh. Nó nặng và chậm hơn cả phần còn lại cộng lại.

**Điều phải tránh**
- Viết luật theo đúng những câu đã thấy. Bản nháp đã cho thấy điều đó: câu đã xem tăng từ 91,7% lên 96,3%, câu chưa xem chỉ từ 89,8% lên 90,6%.
- Sửa một chỗ làm hỏng chỗ khác mà không ai biết.

## 3. Các cách làm

| Cách | Làm gì | Được | Mất |
|---|---|---|---|
| A. Vá từng luật cũ | Sửa thẳng khoảng 189 mẫu regex chạy nối nhau của sea-g2p | Ít mã mới | Mẫu sau ăn kết quả mẫu trước, sửa một chỗ dễ vỡ chỗ khác. Khó theo bản mới của sea-g2p |
| **B. Thêm lớp đọc phía trước (đã chọn)** | Các "bộ đọc" nhỏ nhận ra từng kiểu chữ kèm ngữ cảnh, đọc luôn và che lại. Phần không ai nhận thì đi qua mã cũ | Câu không có gì đặc biệt cho kết quả giống hệt bây giờ, chứng minh được. Từng bộ đọc bật tắt, chấm riêng | Hai lớp cùng tồn tại |
| C. Viết lại hết | Tách từ, phân loại từng từ, rồi đọc | Sạch nhất | Mất mấy tháng mới bằng lại 234/234 câu thường và 3.127 ca đối chiếu đang có |

Chọn B. Mã cũ đã có sẵn cơ chế che (`masks.hide`, `masks.restore`), nên lớp mới gắn vào một chỗ duy nhất.

## 4. Kiến trúc

```
văn bản
  │ 1. sửa ký tự        chữ giả dạng, chữ toán, dấu trang trí → chữ thường
  │ 2. nhớ định nghĩa   "bất động sản (BĐS)" → trong bài này BĐS là bất động sản
  │ 3. các bộ đọc       viết tắt, số, dấu gạch, chữ nhắn tin → đọc xong thì che lại
  │ 4. mã cũ            phần còn lại, như 0.13.1
  │ 5. chọn thứ tiếng   từ có ở cả hai tiếng
  │ 6. tra từ điển      có thì lấy, không có thì cắt hoặc đoán
  ▼
chuỗi âm cho model
```

### 4.1 Sửa ký tự
- Mở rộng `foldCharacters`: chữ toán ("𝟐𝟓"), chữ ghép ("ﬁ"), số trong vòng tròn, "Ð" thành "Đ", "Ƣ" thành "Ư", "№" thành "số".
- Chữ giả dạng (Hy Lạp, Cyrillic, ký hiệu phiên âm đứng thay chữ Latin) chỉ đổi khi từ đó trộn nhiều bảng chữ, và sau khi đổi thì ra âm tiết tiếng Việt hoặc từ có trong từ điển. Từ toàn chữ Hy Lạp hay Nga giữ nguyên.
- Bảng chữ giống nhau lấy từ `confusables.txt` của Unicode (giấy phép Unicode, cho dùng lại, phải ghi công).
- "|", ">>>", "=>", "#" đứng làm trang trí thì bỏ.

### 4.2 Nhớ định nghĩa trong bài
- Gặp "cụm từ (VIẾT TẮT)" mà chữ đầu các từ khớp thì nhớ cho tới hết văn bản đó.
- Đây là chỗ chắc nhất để đọc chữ viết tắt, và sea-g2p không có. Thử trên 10.040 trang: bắt được 74 chữ, xem bằng mắt 45 chữ đầu đều đúng nghĩa.
- Chỉ nhớ trong một lần gọi. Hai lần gọi không ảnh hưởng nhau.

### 4.3 Các bộ đọc
Mỗi bộ đọc trả về các đoạn nó chắc chắn. Chạy theo thứ tự cố định, bộ trước nhận rồi thì bộ sau không đụng vào.

| Bộ đọc | Nhận gì | Cần thấy gì mới đọc |
|---|---|---|
| Viết tắt | "CSKH", "ATVSTP" | Bảng một nghĩa thì đọc. Nhiều nghĩa ("ĐT", "TT", "HP") thì phải có từ gợi nghĩa cạnh đó, không có thì để mã cũ đánh vần |
| Từ tiếng Anh viết hoa | "ONLINE", "LINK" | Là từ thường gặp, và CMUdict không ghi kiểu đánh vần (như "FBI"). Cả câu viết hoa thì ưu tiên tiếng Việt |
| Ngày, phân số, tỷ số | "3/4", "5-0" | Từ đứng trước hoặc sau ("tỉ lệ", "chiều", "thắng") |
| Tiền | "45k", "1tr250", "15-20k" | "4K", "5K" cạnh video hay khẩu hiệu thì không phải tiền |
| Khoảng | "8:00 - 17:00", "90.000đ - 100.000đ" | Hai bên cùng kiểu |
| Số điện thoại, mã | "0912.345.678", "mã OTP 482913" | Đầu số, hoặc từ báo trước |
| Số La Mã | "giai đoạn IV", "Gioan Phaolô II" | Từ báo trước, hoặc đứng sau tên riêng |
| Đơn vị | "220V", "60m²", "6 tấn/ha" | Chữ "V", "A" phải đi với số |
| Dấu "/" giữa hai từ | "mua/tìm" | Không phải đơn vị, đường dẫn, địa chỉ |
| Chữ nhắn tin | "ko", "đc" | Từ hai chữ trở lên: câu phải là tiếng Việt. Chữ một ký tự: câu phải có ít nhất hai dấu hiệu nhắn tin |

### 4.4 Chọn thứ tiếng
- Bây giờ 231 từ có ở cả hai tiếng đọc theo từ gần nhất chỉ thuộc một tiếng. Vì vậy "camera an ninh" đọc "an" kiểu Anh.
- Thay bằng điểm cộng: từ đó thường là tiếng nào, có thành cặp quen với từ bên cạnh không ("an ninh", "sân bay"), có viết hoa giữa câu không, hàng xóm là tiếng gì.
- Chỉ dùng cặp từ thôi là chưa đủ: thử trên 1.729 chỗ đang đọc kiểu Anh thì nó lật nhầm "the", "man", "le". Nên cần cả bốn dấu hiệu.

### 4.5 Từ điển riêng
Thay `sea_g2p.bin` (62,8 MB, phải tải) bằng dữ liệu tự làm, khoảng 4 MB, nằm sẵn trong chương trình:
- **Tiếng Việt:** đọc bằng luật từ âm đầu, vần và thanh, cộng bảng từ không nhấn. Từ gõ thiếu dấu mà không ai viết như thế thì lấy dấu hay gặp nhất ("khong" là "không"). Mục nào khác `sea_g2p.bin` thì nằm trong `testdata/vi_dict_differences.tsv` kèm lý do, và test hỏng nếu có mục khác nữa.
- **Tiếng Anh:** 124.880 từ của CMUdict (giấy phép kiểu BSD), đổi sang bảng âm của model bằng một bảng luật theo ngữ cảnh.
- **Từ lạ:** theo thứ tự: không có nguyên âm thì đánh vần; tên Latin và tên có dấu nháy thì theo luật riêng; cắt được thành các từ tiếng Anh quen thì đọc ghép ("vin-homes"); họ tên viết liền, tiếng Việt viết liền không dấu, từ trộn hai thứ tiếng thì cắt theo âm tiết; tên Trung, đuôi tên hãng, tên Nhật thì theo luật riêng; còn lại thì đoán bằng bảng thống kê chữ với âm học từ CMUdict. Chuỗi không ai đọc nổi thì cắt như 0.13.1.
- **Tên Việt Nam và thương hiệu:** bảng tự viết cho những tên hay gặp mà đoán không ra ("Zalo", "Shopee", "inox").

`sea_g2p.bin` vẫn mở được qua `Options.DictPath`, để ai cần giống hệt sea-g2p và để chạy bộ đối chiếu.

Vì sao dám đổi: máy nghe 50 câu tiếng Anh với hai giọng thì từ điển tự làm sai 39 từ, từ điển cũ sai 43 từ trên 920. Trước khi đổi hẳn, bạn nghe 10 cặp câu cũ và mới.

### 4.6 Tính năng
- `Options.Pronunciations map[string]string`: chữ nào đọc thế nào, ví dụ `"NĐ-CP": "nghị định chính phủ"`. Luôn thắng mọi bộ đọc.
- `Options.PlainChat bool`: tắt việc đọc chữ nhắn tin thành từ.
- `Options.Math bool`: đọc công thức LaTeX. Mã đã có sẵn, chỉ cần mở ra.

### 4.7 Cách nói đã chốt
- 8:00 là "tám giờ", không phải "tám giờ không phút".
- Tỷ số 2-1 là "hai một".
- 1/2 là "một phần hai".
- km² là "ki lô mét vuông".
- 1tr250 là "một triệu hai trăm năm mươi nghìn".
- Chữ P đọc là "pê", sea-g2p đọc là "phê".
- Chữ viết tắt nhiều nghĩa mà không rõ nghĩa thì đánh vần.

## 5. Thay cho bộ đối chiếu chính xác

Bây giờ có 3.127 ca phải giống hệt 0.13.1. Luật mới:

1. Bộ 3.127 ca giữ nguyên và vẫn chạy trong CI.
2. Ca nào cố ý khác thì ghi một dòng vào `improvements.tsv`: câu, kết quả mới, bộ đọc nào, vì sao.
3. Khác mà không có trong file thì test hỏng. Có trong file mà hết khác cũng hỏng.
4. Câu không bộ đọc nào nhận thì kết quả phải giống hệt mã cũ. Kiểm trên 20.000 câu.
5. Có thêm test bảng điểm: 460 câu tự viết, không nhóm nào được thấp hơn sea-g2p, và không câu nào đang đúng thành sai.

## 6. Giữ điểm cho thật

- **Ghi đáp án trước, chạy sau.** Nhãn được băm SHA-256 và lưu lại trước khi máy đọc lần đầu. Mọi lần sửa nhãn ghi vào nhật ký.
- **Bộ niêm phong mới.** 500 câu web ngẫu nhiên từ trang chưa dùng, gắn nhãn trước khi viết bộ đọc đầu tiên, chỉ chấm một lần ở bước cuối và chỉ xem tổng điểm. 256 câu niêm phong cũ đã mở, giờ là bộ để làm việc.
- **Cổng của mỗi bước.** Chạy cũ và mới trên ít nhất 5.000 câu lạ, lấy tối đa 100 câu đổi cách đọc ra xét từng câu. Qua cổng khi ít nhất 90% số câu đổi là tốt hơn và không quá 3% là hỏng. Không qua thì thu hẹp bộ đọc hoặc bỏ. Bản nháp hỏng 8%, nên chưa qua.
- **Ai xét:** mình xét, và mình cũng là người viết luật, nên có thể thiên vị. Để bớt, file đối chiếu nào cũng lưu lại cho bạn xem, và chỗ nào hai người Việt có thể đọc khác nhau thì gom riêng hỏi bạn.
- **Bản mới của sea-g2p.** Trước mỗi lần phát hành, chấm lại với bản mới nhất của họ. Dòng nào họ vượt lên thì sửa xong mới phát hành.
- Câu lấy từ web và từ sách của bạn không vào repo. Repo chỉ giữ 460 câu tự viết và các con số.

## 7. Nguồn dữ liệu

| Dữ liệu | Nguồn | Giấy phép |
|---|---|---|
| Từ tiếng Anh thường gặp | ESDB (SCOWL), 33 từ của sea-g2p và các từ tự viết | kiểu MIT |
| Âm tiết, cặp âm tiết tiếng Việt | 306 văn bản luật, các cặp âm tiết và tên người tự viết | văn bản luật không thuộc phạm vi bảo hộ; UTS_VLC ghi MIT |
| Cách đọc tiếng Anh | CMUdict, commit `7479086` | kiểu BSD |
| Từ hay gõ thiếu dấu | đếm trên một mẫu FineWeb-2, sửa tay | ODC-By 1.0, ghi tên trong NOTICE |
| Chữ giống nhau | Unicode `confusables.txt` | giấy phép Unicode |
| Bảng viết tắt, tên, thương hiệu | tự viết, soát bằng cụm "tên đầy đủ (VIẾT TẮT)" đếm trên FineWeb-2 | của dự án; ghi tên FineWeb-2 (ODC-By) |

Giấy phép của ESDB, UTS_VLC và CMUdict đã mở ra đọc. Trang của FineWeb-2 và FineWeb ghi ODC-By 1.0. Của `confusables.txt` mới ghi theo hiểu biết, phải mở đọc trước khi dùng. Đây không phải tư vấn pháp lý.

Bộ đổi từ ký hiệu CMUdict sang bảng âm của model là luật viết tay trong mã. Không chép mục nào của `sea_g2p.bin` vào dữ liệu mới.

## 8. Không hứa

- **Đúng 100%.** "ĐT" là điện thoại, đội tuyển hay đường tỉnh thì có câu người đọc cũng phải đoán.
- **Hơn ở câu thường.** sea-g2p đã đúng hết, chỉ bằng được.
- **Phân biệt tr với ch, s với x.** Model được dạy bằng bảng âm gộp các cặp này. Muốn tách phải dạy lại model.
- **Giọng hay hơn.** G2P chỉ quyết định đọc chữ gì. Chất giọng là việc của model.
- **Hơn mọi bản sea-g2p sau này.** Chỉ hứa hơn các bản ghi ở đầu trang, và chấm lại khi có bản mới.
- **Câu nào cũng không tệ đi.** Hứa được là tổng điểm từng mặt không giảm, và mọi chỗ đổi trong bộ câu đối chiếu đều được ghi lý do.

## 9. Để người làm tự quyết

- Cách nén bảng n-gram và từ điển, miễn đạt đích bộ nhớ và tốc độ.
- Chia các bộ đọc vào mấy file.
- Danh sách từ gợi nghĩa cụ thể của từng bộ đọc, miễn qua cổng ở mục 6.

## Phụ lục: số đo ngày 2/1/2027

Bản đem chấm:
- **sea-g2p 0.13.1** (`5d805f4`): bản mình đang theo.
- **sea-g2p mới nhất** (main `2bc1c28`, 28/12/2026): chỉ thêm cách đọc tỷ số đứng sau chữ "tỷ số".
- **Nhánh chưa gộp của sea-g2p** (`3910ebe`, 31/12/2026): thêm bảng 1.626 chữ viết tắt. Dự án gốc vẫn đang chạy, nên phải chấm lại mỗi khi họ ra bản mới.
- **Bản Go** trên main: chép đúng 0.13.1, nên mọi điểm đọc chữ đều bằng 0.13.1.

Hai chữ dùng nhiều ở dưới:
- **Trọn câu:** cả câu phải đọc đúng hết, sai một chỗ là tính sai cả câu. Từ tiếng Anh mà đọc kiểu tiếng Việt cũng là sai.
- **Sai âm:** tỉ lệ âm phải sửa để ra cách đọc đúng. "Sai âm 5%" là 20 âm thì lệch 1.

### Bảng điểm

| # | Mặt | sea-g2p 0.13.1 | sea-g2p mới nhất | Bản Go bây giờ | Đích |
|---|---|---|---|---|---|
| 1 | Câu web lấy ngẫu nhiên, 497 câu, trọn câu | 90,7% | 90,7% (nhánh 91,3%) | 90,7% | 95% trên bộ câu mới, chưa ai xem |
| 2 | 460 câu tự viết cho chỗ khó, trọn câu | 76,5% | 76,7% (nhánh 77,4%) | 76,5% | 95% |
| 3 | 478 câu thử của NVIDIA NeMo | 66,3%; 74,1% nếu bỏ khác biệt lối nói | như 0.13.1 (nhánh 74,9%) | như 0.13.1 | 90% |
| 4 | Từ tiếng Anh mà từ điển có, máy nghe lại: số từ nghe sai | 4,7% | như 0.13.1 | 4,7% | không quá 4,7%. Từ điển tự làm đo được 4,2% |
| 5 | Từ, tên lạ mà từ điển không có: đọc đúng | 16,6% (sai âm 26%) | như 0.13.1 | 16,6% | 60% (sai âm 9%), đã đo trên bản thử |
| 6 | Từ có ở cả hai thứ tiếng ("cam", "an", "to"): chọn nhầm tiếng | ước khoảng 5% số lần | như 0.13.1 | như 0.13.1 | 2% |
| 7 | Âm tiết tiếng Việt | đúng, trừ vài vần như "họa", "tọa" | như 0.13.1 | như 0.13.1 | bằng, và sửa các vần đó |
| 8 | Chữ ác ý, 62 kiểu chuỗi lặp | không đo riêng | hỏng từ 300 ký tự; ở 5.000 ký tự 7 kiểu làm hỏng, 8 kiểu treo hơn 3 giây | không hỏng kiểu nào, lâu nhất khoảng 0,1 giây | giữ nguyên |
| 9 | Tốc độ | 4 luồng: 3.377 câu/giây | 1 luồng: 1.243 câu/giây | 4 luồng: 18.914; 1 luồng: 5.101 | 1 luồng ít nhất 3.700 (gấp 3) |
| 10 | Một câu lâu nhất trong 99% số câu | không đo riêng | 1,86 ms | 0,52 ms | dưới 1 ms |
| 11 | Mở lên | không đo riêng | 70 ms | 59 ms | dưới 30 ms |
| 12 | **Bộ nhớ** | 124 MB, trong đó 39 MB là riêng, còn lại chủ yếu là file từ điển mà hệ máy thu hồi được | 116 MB, riêng 22 MB | **143 MB, gần như đều là riêng: kém hơn** | dưới 30 MB |
| 13 | File phải tải kèm | 62,8 MB | như 0.13.1 | 62,8 MB | 0, từ điển khoảng 4 MB nằm sẵn trong chương trình |
| 14 | **Giấy phép** | ba danh sách từ chưa rõ quyền, từ điển không ghi nguồn | như 0.13.1 | như sea-g2p | nguồn nào cũng ghi tên, đều cho dùng thương mại |
| 15 | Cần cài gì | gói Rust biên dịch sẵn theo từng hệ máy | như vậy | không cần gì | giữ nguyên |
| 16 | **Tính năng** | có bảng tự đặt cách đọc, đọc công thức LaTeX, soát chỗ đáng ngờ | như vậy | **thiếu cả ba trong SDK: kém hơn** | có bảng tự đặt cách đọc và công thức LaTeX |
| 17 | Tiếng Thái, tiếng Indonesia | có | có | không có | ngoài phạm vi, như thiết kế cũ |

Dòng 2 là lúc đo lần đầu. Khi viết test, sáu cách đọc mong đợi được chữa lại, nên nay là 77,0%, 77,2% và 77,0% (354, 355 và 354 câu). Nhánh chưa gộp chưa chấm lại.

Dòng 9 đến 12 đo trên máy ảo 4 nhân Xeon với 6.000 câu. Dòng 12 của sea-g2p đã trừ phần của Python.

Dòng 4: 50 câu tiếng Anh, 2 giọng, model thật đọc, whisper-small.en nghe lại. 39 và 43 từ sai trên 920 từ là bằng nhau, chưa đủ để nói từ điển tự làm hay hơn. Nó chỉ cho thấy đổi từ điển không làm giọng tệ đi.

Dòng 5: 1.500 từ có trong CMUdict (phần lớn là tên người, tên đất) mà sea-g2p không có, giữ riêng không cho bản thử học. Tên ghép như "Techcombank", "Vinhomes" thì cách cắt của sea-g2p lại hay hơn, nên bản mới giữ cách cắt đó cho tên ghép và chỉ đoán phần còn lại. Mình xét bằng mắt 90 từ lạ lấy từ web thì sea-g2p sai rõ khoảng 1/3. Trên 1.200 từ cả hai bên đều có, bản thử chỉ đoán thôi đã đúng 78%, từ điển sea-g2p đúng 64%. Hai số này chấm theo CMUdict nên hơi thiên về phía bản thử. Bản trong repo từ Task 3 đúng 60,6%, sai âm 9,6%.

### Lỗi nào hay gặp nhất

Đếm trên câu web ngẫu nhiên, quy về 10.000 câu. Số có chữ "khoảng" là ước từ mẫu nhỏ.

| Nhóm lỗi | Số câu dính | Ví dụ | sea-g2p đọc thành |
|---|---|---|---|
| Từ, tên lạ không có trong từ điển | khoảng 140: 418 câu có từ lạ, khoảng 1/3 đọc sai rõ | "Kurashina", "Domesco", "Yumeno" | cắt vụn: "yum-nâu" |
| Chữ viết tắt tiếng Việt | 106 | "Chăm sóc KH", "Đơn vị: VNĐ", "ATVSTP" | đánh vần từng chữ |
| Chữ giả dạng để né bộ lọc | 91 | "qυγếτ địпҺ" | mất chữ, đọc tên chữ Hy Lạp |
| Từ thuộc cả hai thứ tiếng | khoảng 60 đến 120 | "camera an ninh", "liên bang Fed" | "an", "liên" đọc kiểu Anh |
| Dấu "/" giữa hai từ | khoảng 60 | "mua/tìm", "HIV/AIDS" | "mua trên tìm" |
| Chữ nhắn tin | khoảng 45 | "ko", "đc", "vs", "ntn" | đánh vần hoặc đọc kiểu Anh |
| Từ tiếng Anh viết hoa | khoảng 30 | "Xem LINK tại đây", "Chơi GAME" | "lờ i nờ ca" |
| Dấu trang trí | 49 | "\|Sau đây...\|", ">>> Xem thêm" | "giá trị tuyệt đối của", "lớn hơn lớn hơn" |
| Ngày, phân số, "24/7" | 16 | "Tỉ lệ 3/4 học sinh", "Phục vụ khách hàng 24/7 – vệ sinh sạch sẽ" | "ngày ba tháng tư", "ngày 24 tháng 7" |
| Tiền viết gọn | 12 | "45k", "1tr250" | "bốn mươi lăm ca" |
| Tỷ số | 11 | "nâng tỷ số lên 5-0" | "năm đến không" |
| Đơn vị | khoảng 10 | "điện áp 220V", "60m²" | "vê", "mét bình phương" |
| Số La Mã | 9 | "giai đoạn IV", "khu vực I" | "i vê" |
| Số điện thoại, khoảng giá, giờ | 9 | "Điện thoại: 0912.345.678", "8:00 - 17:00" | thêm "chấm", mất "đến" |

Câu thường, không có số hay chữ lạ, sea-g2p đọc đúng 234 trên 234 câu. Chỗ này chỉ có thể bằng, không thể hơn.

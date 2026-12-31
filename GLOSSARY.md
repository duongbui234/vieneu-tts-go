# VieNeu Go

App chạy trên máy cá nhân, đọc truyện tiếng Việt và thuyết minh tiếng Việt cho video tiếng Anh bằng model VieNeu-TTS.

## Language

**Truyện**:
Một văn bản tiếng Việt dài mà người dùng đưa vào từ một file `.txt` để nghe.
_Avoid_: Sách, tài liệu, văn bản

**Chương**:
Một phần liền mạch của **Truyện**, là đơn vị để chọn nghe và để xuất ra file tiếng.
_Avoid_: Đoạn, phần, tập

**Đọc truyện**:
Tạo tiếng nói cho **Truyện** và phát ngay trong lúc đang tạo, không chờ xong cả **Chương**.
_Avoid_: Chuyển văn bản thành giọng nói, sách nói

**Giọng có sẵn**:
Một trong các giọng do tác giả VieNeu-TTS phát hành kèm model. Khác với giọng nhân bản từ một bản ghi âm.
_Avoid_: Giọng mẫu, giọng mặc định

**Thuyết minh**:
Lời tiếng Việt đọc bằng **Giọng có sẵn**, đè lên tiếng gốc đã vặn nhỏ của một video tiếng Anh và khớp thời gian với hình.
_Avoid_: Lồng tiếng, dịch video

**Câu thoại**:
Một câu nói trong video, gồm lời tiếng Anh, bản dịch tiếng Việt và khung thời gian của nó. Là đơn vị để sửa bản dịch và tạo lại tiếng.
_Avoid_: Phụ đề, cue, dòng

# Phân tích lỗi & Đánh giá theo độ dài câu — Tập Test (tst2013)

Tổng số câu kiểm thử: **1268** câu (`data/processed/test.en` vs `data/references/test.vi`).

## 1. Tổng quan SacreBLEU trên toàn tập Test

| Mô hình / Giải mã | SacreBLEU | Brevity Penalty (BP) | Số token dịch / tham chiếu |
|---|---:|---:|---:|
| Seq2seq LSTM + Attention | **21.26** | 0.9762 | 32,944 / 33,738 |
| Seq2seq (Beam k=4) | **23.05** | 0.9674 | 32,655 / 33,738 |
| Transformer (Greedy) | **27.89** | 0.9679 | 32,672 / 33,738 |
| Transformer (Beam k=4) | **28.49** | 0.9724 | 32,818 / 33,738 |

## 2. Phân tích BLEU theo 3 nhóm độ dài câu nguồn

| Nhóm độ dài | Số câu | Seq2seq Greedy | Seq2seq Beam4 | Transformer Greedy | Transformer Beam4 | Chênh lệch (Tr-Beam4 - Seq-Beam4) |
|---|---:|---:|---:|---:|---:|---:|
| Ngắn (<15 từ) | 485 | 22.73 | 24.29 | 28.93 | **29.87** | +5.58 |
| Trung bình (15–30 từ) | 530 | 21.80 | 23.24 | 28.22 | **28.34** | +5.10 |
| Dài (>30 từ) | 253 | 19.90 | 22.43 | 27.19 | **28.16** | +5.73 |

## 3. Phân tích chi tiết theo 5 khoảng độ dài câu nguồn

| Khoảng độ dài | Số câu | Seq2seq Greedy | Seq2seq Beam4 | Transformer Greedy | Transformer Beam4 | Chênh lệch (Tr-Beam4 - Seq-Beam4) |
|---|---:|---:|---:|---:|---:|---:|
| 1–10 từ | 292 | 21.98 | 23.51 | 28.28 | **29.54** | +6.03 |
| 11–20 từ | 445 | 23.26 | 24.64 | 29.09 | **29.58** | +4.94 |
| 21–30 từ | 278 | 20.88 | 22.41 | 27.78 | **27.74** | +5.33 |
| 31–40 từ | 138 | 21.17 | 23.27 | 27.74 | **28.69** | +5.42 |
| >40 từ | 115 | 18.47 | 21.64 | 26.76 | **27.74** | +6.10 |

## 4. Phân tích định tính 20 câu mẫu đại diện theo độ dài nguồn

> Các câu dưới đây được chọn từ tập Test (`tst2013`, chế độ `representative`) để phục vụ mục **Error Analysis** trong báo cáo ACL.

### Mẫu 01 — Ngắn (<15 từ) — Dịch tốt (Dòng gốc #96, 6 từ)
- **Nguồn (EN):** Remi knows what love is .
- **Tham chiếu (Ref):** Remi biết tình yêu là gì .
- **Seq2seq Greedy** *(sBLEU: 16.52)*: Mimi biết điều gì tình yêu .
- **Seq2seq Beam4** *(sBLEU: 16.52)*: Mimi biết điều gì tình yêu .
- **Transformer Greedy** *(sBLEU: 100.00)*: Remi biết tình yêu là gì .
- **Transformer Beam4** *(sBLEU: 100.00, +0.00)*: Remi biết tình yêu là gì .

### Mẫu 02 — Ngắn (<15 từ) — Dịch tốt (Dòng gốc #106, 7 từ)
- **Nguồn (EN):** But most people don &apos;t agree .
- **Tham chiếu (Ref):** Nhưng hầu hết mọi người không đồng ý .
- **Seq2seq Greedy** *(sBLEU: 100.00)*: Nhưng hầu hết mọi người không đồng ý .
- **Seq2seq Beam4** *(sBLEU: 100.00)*: Nhưng hầu hết mọi người không đồng ý .
- **Transformer Greedy** *(sBLEU: 100.00)*: Nhưng hầu hết mọi người không đồng ý .
- **Transformer Beam4** *(sBLEU: 100.00, +0.00)*: Nhưng hầu hết mọi người không đồng ý .

### Mẫu 03 — Ngắn (<15 từ) — Lỗi/khó (Dòng gốc #775, 7 từ)
- **Nguồn (EN):** It &apos;s much better than that .
- **Tham chiếu (Ref):** Hơn mức đó nhiều chứ
- **Seq2seq Greedy** *(sBLEU: 0.00)*: Tốt hơn thế .
- **Seq2seq Beam4** *(sBLEU: 0.00)*: Tốt hơn thế .
- **Transformer Greedy** *(sBLEU: 0.00)*: Nó tốt hơn thế .
- **Transformer Beam4** *(sBLEU: 0.00, +0.00)*: Nó tốt hơn thế .

### Mẫu 04 — Ngắn (<15 từ) — Lỗi/khó (Dòng gốc #283, 11 từ)
- **Nguồn (EN):** Recast survivors as wonderful , lovable people with full futures .
- **Tham chiếu (Ref):** Viết lại cuộc đời họ như nhưng người hạnh phúc , đáng yêu với tương lai rộng mở .
- **Seq2seq Greedy** *(sBLEU: 2.44)*: Những người sống sót rất nhanh , có thể có những người có thể tạo ra những cuộc sống đầy đủ .
- **Seq2seq Beam4** *(sBLEU: 2.52)*: Những người sống sót rất tuyệt vời , người ta có thể có những con linh tinh đầy đủ .
- **Transformer Greedy** *(sBLEU: 3.80)*: Những người sống sót như những người sống sót tuyệt vời , có thể làm cho những người có những cuộc sống đầy những tương lai .
- **Transformer Beam4** *(sBLEU: 2.57, -1.23)*: Những người sống sót như những người sống sót tuyệt vời , đầy những người có khả năng sinh sản .

### Mẫu 05 — Trung bình (15–30 từ) — Beam4 sửa lỗi Greedy (Dòng gốc #1167, 15 từ)
- **Nguồn (EN):** Astonishingly , slavery generates profits of more than $ 13 billion worldwide each year .
- **Tham chiếu (Ref):** Thật kinh ngạc , chế độ nô lệ tạo ra lợi nhuận hơn 13 tỉ đô-la mỗi năm trên toàn thế giới .
- **Seq2seq Greedy** *(sBLEU: 24.71)*: Một cách cực kỳ ấn tượng , nô lệ tạo ra lợi nhuận từ giá trị 13 tỷ đô la mỗi năm .
- **Seq2seq Beam4** *(sBLEU: 24.71)*: Một cách cực kỳ ấn tượng , nô lệ tạo ra lợi nhuận từ giá trị 13 tỷ đô la mỗi năm .
- **Transformer Greedy** *(sBLEU: 19.33)*: Thật đáng buồn , nô lệ rất lớn so với hơn 13 tỉ đô la trên toàn thế giới mỗi năm .
- **Transformer Beam4** *(sBLEU: 50.41, +31.08)*: Thật thú vị , chế độ nô lệ tạo ra nhiều lợi nhuận hơn 13 tỉ đô la trên toàn thế giới mỗi năm .

### Mẫu 06 — Trung bình (15–30 từ) — Beam4 sửa lỗi Greedy (Dòng gốc #1250, 21 từ)
- **Nguồn (EN):** I remember looking into their tired , bloodshot eyes , for many of them had been underground for 72 hours .
- **Tham chiếu (Ref):** Tôi vẫn nhớ khi nhìn vào đôi mắt đỏ quạch , mệt mỏi của họ vì nhiều người đã ở dưới lòng đất tới 72 giờ .
- **Seq2seq Greedy** *(sBLEU: 11.36)*: Tôi nhớ mình nhìn vào mắt , mệt mỏi , trong nhiều người đã từng sống dưới đất 72 tiếng .
- **Seq2seq Beam4** *(sBLEU: 17.92)*: Tôi nhớ mình nhìn vào những đôi mắt mệt mỏi của họ , cho nhiều người trong số họ đã làm ngầm dưới 72 giờ .
- **Transformer Greedy** *(sBLEU: 8.26)*: Tôi nhớ là nhìn vào mắt họ , đốm sáng , trong số họ đã bị ảnh hưởng dưới lòng đất trong 72 tiếng .
- **Transformer Beam4** *(sBLEU: 38.69, +30.43)*: Tôi nhớ khi nhìn vào đôi mắt mệt mỏi của họ , chụp máu , trong nhiều người trong số họ đã ở dưới lòng đất trong 72 tiếng .

### Mẫu 07 — Trung bình (15–30 từ) — Beam4 sửa lỗi Greedy (Dòng gốc #219, 15 từ)
- **Nguồn (EN):** I also didn &apos;t know that the second step is to isolate the victim .
- **Tham chiếu (Ref):** Tôi cũng không biết rằng giai đoạn thứ hai là cô lập nạn nhân .
- **Seq2seq Greedy** *(sBLEU: 51.81)*: Tôi cũng không biết rằng bước thứ hai là cô lập dị nạn .
- **Seq2seq Beam4** *(sBLEU: 40.73)*: Tôi cũng không biết rằng bước thứ hai là phản kháng nạn nhân .
- **Transformer Greedy** *(sBLEU: 31.33)*: Tôi cũng không biết bước thứ hai là làm cô độc nạn nhân .
- **Transformer Beam4** *(sBLEU: 57.74, +26.41)*: Tôi cũng không biết rằng bước thứ hai là để cô lập nạn nhân .

### Mẫu 08 — Trung bình (15–30 từ) — Dịch tốt (Dòng gốc #287, 15 từ)
- **Nguồn (EN):** I would like to talk to you about a very special group of animals .
- **Tham chiếu (Ref):** Tôi muốn nói chuyện với các bạn về một nhóm động vật rất đặc biệt
- **Seq2seq Greedy** *(sBLEU: 57.31)*: Tôi muốn nói với các bạn về một nhóm các loài động vật rất đặc biệt .
- **Seq2seq Beam4** *(sBLEU: 80.03)*: Tôi muốn nói với các bạn về một nhóm động vật rất đặc biệt .
- **Transformer Greedy** *(sBLEU: 80.03)*: Tôi muốn nói với các bạn về một nhóm động vật rất đặc biệt .
- **Transformer Beam4** *(sBLEU: 80.03, +0.00)*: Tôi muốn nói với các bạn về một nhóm động vật rất đặc biệt .

### Mẫu 09 — Trung bình (15–30 từ) — Còn lỗi (Dòng gốc #445, 24 từ)
- **Nguồn (EN):** Because in the mean time , the German Constitutional Court ruled that the implementation of this E.U. directive into German law was unconstitutional .
- **Tham chiếu (Ref):** Bởi vì tại thời điểm đó , toà án hiến pháp liên bang đã quy định rằng chỉ thị của Uỷ ban châu Âu này không có hiệu lực trong hệ thống hiến pháp của nước Đức
- **Seq2seq Greedy** *(sBLEU: 3.05)*: Bởi vì trong thời gian có nghĩa là chiến dịch Conneclitan đã giải phóng sự kết thúc của E.Uhua và đạo luật của Đức về Đức man là không hợp pháp .
- **Seq2seq Beam4** *(sBLEU: 2.98)*: Bởi vì trong thời gian có nghĩa là chiến dịch Conneclitan giải quyết điều luật của E.U. Phương trình chuyển đổi của đạo luật của Đức người là không hợp pháp .
- **Transformer Greedy** *(sBLEU: 3.68)*: Bởi vì trong thời gian đó , luật sư Đức Hiến pháp luật đã dẫn đến việc thực hiện việc gây ấn tượng của E.U. hướng dẫn của luật Đức là không hợp pháp .
- **Transformer Beam4** *(sBLEU: 3.12, -0.56)*: Bởi vì trong thời gian có nghĩa là , luật sư Đức Hiến trúc sư đã dẫn dắt điều này đến luật E.U. hướng dẫn của luật Đức là không hợp pháp .

### Mẫu 10 — Trung bình (15–30 từ) — Còn lỗi (Dòng gốc #13, 25 từ)
- **Nguồn (EN):** A lifeless woman was lying on the ground , while an emaciated child in her arms just stared helplessly at his mother &apos;s face .
- **Tham chiếu (Ref):** Trên nền nhà ga là xác chết của một người đàn bà hai tay vẫn đang ôm một đứa bé hốc hác và đứa bé chỉ biết nhìn chằm chằm vào khuôn mặt của mẹ nó .
- **Seq2seq Greedy** *(sBLEU: 2.90)*: Một người phụ nữ sư sư sư nằm trên mặt đất , trong khi một đứa trẻ thân bị ở trong tay của cô ấy chỉ làm bất cứ ai trong số các bạn mẹ .
- **Seq2seq Beam4** *(sBLEU: 2.82)*: Một người phụ nữ sư phụ nữ đang nằm trên mặt đất , trong khi một đứa trẻ thân thiện trong vũ trụ của chúng ta đã làm bất kỳ mặt nào trong gương mặt mẹ .
- **Transformer Greedy** *(sBLEU: 2.65)*: Một phụ nữ sống sót trên mặt đất , trong khi một đứa trẻ bị bóp méo trong tay cô ấy chỉ bị sửng trong mặt mẹ .
- **Transformer Beam4** *(sBLEU: 3.44, +0.79)*: Một người phụ nữ sống sót nằm trên mặt đất , trong khi một đứa trẻ hiện diện trong cánh tay của cô vừa thấy bất lực trong khuôn mặt mẹ .

### Mẫu 11 — Dài (>30 từ) — Beam4 cải thiện rõ (Dòng gốc #639, 36 từ)
- **Nguồn (EN):** Because I &apos;m not in charge of anything , and you could be the editor in chief of American Vogue or the CEO of H &amp; amp ; M , or the next Steven Meisel .
- **Tham chiếu (Ref):** Vì chị không có quyền lực nào cả , còn em có thể là tổng biên tập của tạp chí Vogue ở Mỹ hoặc Tổng giám đốc của H &amp; amp ; M , hoặc Steven Meisel tương lai .
- **Seq2seq Greedy** *(sBLEU: 5.57)*: Bởi vì tôi không chịu trách nhiệm bất kỳ thứ gì , và bạn có thể là biên tập hay ở trung tâm của người Mỹ , hay là CEO của Ấn Độ , hay là Marst Meisel .
- **Seq2seq Beam4** *(sBLEU: 3.49)*: Bởi vì tôi không phải chịu trách nhiệm bất kỳ thứ gì , và bạn có thể trở thành biên tập hay ở trung tâm của người Mỹ , hay là CEO của Mương Mạng Marke .
- **Transformer Greedy** *(sBLEU: 5.42)*: Bởi vì tôi không chịu trách nhiệm của bất cứ điều gì , và bạn có thể là biên tập viên trong trưởng phòng thủ của Giọng nói Mỹ hay CEO của người Mỹ , M hoặc người tiếp theo .
- **Transformer Beam4** *(sBLEU: 24.12, +18.69)*: Bởi vì tôi không phải chịu trách nhiệm của bất cứ điều gì , và bạn có thể là biên tập viên của lời nói của người Mỹ hay vị giám đốc của H &amp; amp ; M , hay là người Steven Meisel .

### Mẫu 12 — Dài (>30 từ) — Beam4 cải thiện rõ (Dòng gốc #311, 35 từ)
- **Nguồn (EN):** Recent studies have shown that in areas where there are no vultures , carcasses take up to three to four times to decompose , and this has huge ramifications for the spread of diseases .
- **Tham chiếu (Ref):** những nghiên cứu gần nhất đã cho thấy tại những khu vực mà không có kền kền xác chết cần khoảng thời gian gấp 3 đến 4 lần để phân huỷ , và hệ quả to lớn từ việc này là sự lây lan của bệnh tật .
- **Seq2seq Greedy** *(sBLEU: 15.26)*: Các nghiên cứu hoàn toàn có thể thấy được trong các khu vực mà không có các cuộc sống , có chất dinh dưỡng để nâng cao đến ba đến 4 lần để giảm thiểu , và điều này có tỉ lệ khổng lồ cho bệnh dịch lây lan .
- **Seq2seq Beam4** *(sBLEU: 23.17)*: Các nghiên cứu căn bản đã cho thấy rằng trong các khu vực nơi mà không có các cuộc nổi dậy , tim mạch giãn lên tới ba đến 4 lần để giải mã , và điều này có tỉ lệ khổng lồ cho sự lây lan của bệnh tật .
- **Transformer Greedy** *(sBLEU: 7.31)*: Các nghiên cứu gần đây cho thấy rằng ở những vùng mà không có sự kỵ trang , sảy may mắn tăng lên đến ba lần để giải quyết , và điều này có rất nhiều sự phân biệt đối với các bệnh truyền nhiễm .
- **Transformer Beam4** *(sBLEU: 25.01, +17.70)*: Những nghiên cứu gần đây cho thấy rằng trong những khu vực mà không hề có sự kìm kẹp , chất tẩy lên tới 3 đến 4 lần để xác định , và điều này có rất lớn cho sự lây lan của các bệnh .

### Mẫu 13 — Dài (>30 từ) — Giữ ngữ cảnh tốt (Dòng gốc #1155, 33 từ)
- **Nguồn (EN):** We started talking about slavery , and really , I started learning about slavery , for I had certainly known it existed in the world , but not to such a degree .
- **Tham chiếu (Ref):** Chúng tôi bắt đầu nói về nô lệ , và thực sự , tôi bắt đầu tìm hiểu về nô lệ vì tôi đã biết chắc rằng nó tồn tại trên thế giới , nhưng không đến mức đó .
- **Seq2seq Greedy** *(sBLEU: 54.72)*: Chúng tôi bắt đầu bàn về nô lệ , và thực sự , tôi bắt đầu học về nô lệ , cho tôi chắc chắn nó tồn tại trên thế giới , nhưng không phải là một tấm bằng .
- **Seq2seq Beam4** *(sBLEU: 57.41)*: Chúng tôi bắt đầu bàn về nô lệ , và thực sự , tôi bắt đầu học về nô lệ , vì tôi chắc chắn rằng nó tồn tại trên thế giới , nhưng không phải với một mức độ .
- **Transformer Greedy** *(sBLEU: 62.16)*: Chúng tôi bắt đầu nói về nô lệ , và thực sự , tôi bắt đầu học về nô lệ , cho tôi đã biết nó tồn tại trên thế giới , nhưng không phải đến một mức độ như thế .
- **Transformer Beam4** *(sBLEU: 65.59, +3.42)*: Chúng tôi bắt đầu nói về nô lệ , và thực sự , tôi bắt đầu học về nô lệ , vì tôi đã biết rằng nó tồn tại trên thế giới , nhưng không phải đến một mức độ như vậy .

### Mẫu 14 — Dài (>30 từ) — Giữ ngữ cảnh tốt (Dòng gốc #397, 37 từ)
- **Nguồn (EN):** But when I am back in Afghanistan , when I see the students in my school and their parents who advocate for them , who encourage them , I see a promising future and lasting change .
- **Tham chiếu (Ref):** Nhưng khi tôi trở về Afghanistan , khi tôi thấy học sinh trong trường của tôi và cha mẹ họ ủng hộ họ , khuyến khích họ , tôi thấy một tương lai hứa hẹn và sự thay đổi sẽ tồn tại lâu dài .
- **Seq2seq Greedy** *(sBLEU: 42.09)*: Nhưng khi tôi trở lại Afghanistan , khi tôi học sinh học ở trường và mẹ bố mẹ người ủng hộ họ , họ khuyến khích họ , tôi thấy một cuộc tương lai đầy hứa hẹn và sự thay đổi .
- **Seq2seq Beam4** *(sBLEU: 42.87)*: Nhưng khi tôi trở lại Afghanistan , khi tôi học sinh học trong trường học và bố mẹ người ủng hộ họ , họ khuyến khích họ , tôi thấy một cuộc tương lai đầy hứa hẹn và sự thay đổi .
- **Transformer Greedy** *(sBLEU: 49.86)*: Nhưng khi tôi trở lại Afghanistan , khi tôi thấy những sinh viên ở trường và bố mẹ họ ủng hộ họ , khuyến khích họ , tôi thấy một tương lai đầy hứa hẹn và thay đổi .
- **Transformer Beam4** *(sBLEU: 56.40, +6.54)*: Nhưng khi tôi trở về Afghanistan , khi tôi thấy những sinh viên ở trường và bố mẹ họ ủng hộ họ , khuyến khích họ , tôi thấy một tương lai đầy hứa hẹn và thay đổi .

### Mẫu 15 — Dài (>30 từ) — Mất thông tin / sai nghĩa (Dòng gốc #1240, 31 từ)
- **Nguồn (EN):** Driving down a road in Ghana with partners of Free the Slaves , a fellow abolitionist on a moped suddenly sped up to our cruiser and tapped on the window .
- **Tham chiếu (Ref):** Lái xe trên đường ở Ghana , cũng những đồng nghiệp trong tổ chức Giải phóng Nô lệ , 1 anh bạn thuộc những người theo chủ nghĩa bãi nô đi xe gắn máy bất ngờ tăng tốc lên ngang xe chúng tôi và gõ vào cửa kính .
- **Seq2seq Greedy** *(sBLEU: 4.39)*: Khi đi xuống một đường ở Ghana với các đối tác của Free , Fulbia , một người đồng nghiệp đã bị bẫy bẫy một cái bẫy bẫy lên cửa sổ và cào lên trên cửa sổ .
- **Seq2seq Beam4** *(sBLEU: 2.28)*: Khi đi theo một đường kẻ ở Ghana với Free Slaves , một đồng nghiệp của ông đã bị phá huỷ một cách đột quỵ với cái bồn cát .
- **Transformer Greedy** *(sBLEU: 4.03)*: Đi xuống một con đường ở Ghana với những đối tác của Fashves , một người đồng hành trên một người bị đánh đập vào chiếc xe bỗng nhiên bị vỡ ra trên cửa sổ và té lên cửa sổ .
- **Transformer Beam4** *(sBLEU: 4.08, +0.05)*: Đi xuống một con đường ở Ghana với những đối tác của Fashves , một người đồng hành trên một người bị bỗng dưng chạy trên cửa sổ và đập vào cửa sổ .

### Mẫu 16 — Dài (>30 từ) — Mất thông tin / sai nghĩa (Dòng gốc #1254, 31 từ)
- **Nguồn (EN):** In fact , it &apos;s very likely that this muscular person will end up like this one here , racked with tuberculosis and mercury poisoning in just a few years .
- **Tham chiếu (Ref):** Thực tế , nhiều khả năng người cơ bắp này cuối cùng sẽ giống người này , bị bệnh lao hành hạ và nhiễm độc thuỷ ngân trong vài năm nữa .
- **Seq2seq Greedy** *(sBLEU: 4.34)*: Trên thực tế , nó có khả năng là người này có thể kết thúc như thế này đây , với việc nuôi nâu với ống lao phổi và sự phân biệt chủng tộc trong một vài năm .
- **Seq2seq Beam4** *(sBLEU: 4.49)*: Trên thực tế , nó có khả năng là những người thiết lập đột ngột này sẽ kết thúc như thế này đây , bị mắc phải với ống lao phổi và công ty trong một vài năm .
- **Transformer Greedy** *(sBLEU: 6.33)*: Thực ra , có lẽ người nhện này sẽ kết thúc như thế này đây , chạy đua với lao phổi và thuỷ thủ trong vài năm .
- **Transformer Beam4** *(sBLEU: 4.82, -1.51)*: Trên thực tế , nó có khả năng là người cắt lớp này sẽ kết thúc như thế này đây , chạy đua với lao phổi và thuỷ thủ trong vòng vài năm .

### Mẫu 17 — Từ hiếm / Subword BPE — Thử thách ngữ nghĩa (Dòng gốc #339, 14 từ)
- **Nguồn (EN):** My father was listening to BBC News on his small , gray radio .
- **Tham chiếu (Ref):** Bố tôi lúc ấy đang nghe tin tức BBC trên chiếc radio màu xám nhỏ của ông ấy
- **Seq2seq Greedy** *(sBLEU: 5.22)*: Bố tôi là nghe BBC News trên radio , radio .
- **Seq2seq Beam4** *(sBLEU: 5.22)*: Bố tôi đã nghe BBC News trên radio , radio .
- **Transformer Greedy** *(sBLEU: 3.23)*: Cha tôi nghe BC News trên đài phát thanh nhỏ , đài phát thanh xám .
- **Transformer Beam4** *(sBLEU: 3.14, -0.08)*: Cha tôi đã lắng nghe BBC News trên đài phát thanh nhỏ .

### Mẫu 18 — Từ hiếm / Subword BPE — Thử thách ngữ nghĩa (Dòng gốc #942, 12 từ)
- **Nguồn (EN):** In the trenches . Richard Turere , you are something else .
- **Tham chiếu (Ref):** Richard Turere , cháu thật khác biệt .
- **Seq2seq Greedy** *(sBLEU: 3.22)*: Trong những con đường . Và Thổ Nhĩ Kỳ , bạn là một thứ khác .
- **Seq2seq Beam4** *(sBLEU: 3.23)*: Trong quá trình tìm kiếm . Richard Thổ Nhĩ Kỳ , bạn là một thứ khác .
- **Transformer Greedy** *(sBLEU: 4.02)*: Trong các cuộc thi . Richard Turet , bạn là một thứ khác .
- **Transformer Beam4** *(sBLEU: 3.23, -0.78)*: Trong các cuộc thi . Richard Thổ Nhĩ Kỳ , các bạn là một thứ khác .

### Mẫu 19 — Từ hiếm / Subword BPE — Beam4 cải thiện (Dòng gốc #761, 10 từ)
- **Nguồn (EN):** We can do high-frequency monitoring to get objective data .
- **Tham chiếu (Ref):** Chúng tôi có thể thực hiện sự quan sát với tần số cao để có được dữ liệu nhắm đến .
- **Seq2seq Greedy** *(sBLEU: 5.88)*: Chúng ta có thể làm theo dõi các công cụ có khả năng tải dữ liệu .
- **Seq2seq Beam4** *(sBLEU: 6.31)*: Chúng ta có thể xem xét theo dõi số lượng tin cậy để xem xét dữ liệu khách quan .
- **Transformer Greedy** *(sBLEU: 5.38)*: Chúng ta có thể giám sát các dữ liệu khách quan .
- **Transformer Beam4** *(sBLEU: 38.21, +32.83)*: Chúng ta có thể theo dõi tần số cao để có được dữ liệu khách quan .

### Mẫu 20 — Từ hiếm / Subword BPE — Beam4 cải thiện (Dòng gốc #760, 12 từ)
- **Nguồn (EN):** No need to go to the clinic for a routine checkup .
- **Tham chiếu (Ref):** Không cần phải đi đến phòng khám để kiểm tra định kì .
- **Seq2seq Greedy** *(sBLEU: 19.89)*: Không cần phải đến phòng khám bệnh nhân .
- **Seq2seq Beam4** *(sBLEU: 19.89)*: Không cần phải đến phòng khám bệnh nhân .
- **Transformer Greedy** *(sBLEU: 20.80)*: Không cần phải đến phòng khám cho một cuộc kiểm tra thường xuyên .
- **Transformer Beam4** *(sBLEU: 50.17, +29.36)*: Không cần phải đến phòng khám để kiểm tra thường xuyên .

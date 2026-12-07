# Phân tích lỗi & Đánh giá theo độ dài câu — Tập Test (tst2013)

Tổng số câu kiểm thử: **1268** câu (`data/processed/test.en` vs `data/references/test.vi`).

## 1. Tổng quan SacreBLEU trên toàn tập Test

| Mô hình / Giải mã | SacreBLEU | Brevity Penalty (BP) | Số token dịch / tham chiếu |
|---|---:|---:|---:|
| Transformer (Greedy) | **26.97** | 0.9741 | 32,876 / 33,738 |
| Transformer (Beam k=4) | **27.94** | 0.9701 | 32,744 / 33,738 |
| Seq2seq LSTM + Attention | **21.28** | 0.9760 | 32,938 / 33,738 |

## 2. Phân tích BLEU theo 3 nhóm độ dài câu nguồn

| Nhóm độ dài | Số câu | Seq2seq LSTM | Transformer Greedy | Transformer Beam4 | Chênh lệch (Beam4 - Seq2seq)
|---|---:|---:|---:|---:|---:|
| Ngắn (<15 từ) | 485 | 22.73 | 27.98 | **28.76** | +6.03 |
| Trung bình (15–30 từ) | 530 | 21.85 | 27.54 | **28.25** | +6.40 |
| Dài (>30 từ) | 253 | 19.89 | 26.03 | **27.36** | +7.47 |

## 3. Phân tích chi tiết theo 5 khoảng độ dài câu nguồn

| Khoảng độ dài | Số câu | Seq2seq LSTM | Transformer Greedy | Transformer Beam4 | Chênh lệch (Beam4 - Seq2seq)
|---|---:|---:|---:|---:|---:|
| 1–10 từ | 292 | 21.98 | 28.56 | **28.76** | +6.78 |
| 11–20 từ | 445 | 23.35 | 28.22 | **28.88** | +5.53 |
| 21–30 từ | 278 | 20.88 | 26.85 | **27.80** | +6.92 |
| 31–40 từ | 138 | 21.13 | 26.37 | **27.63** | +6.50 |
| >40 từ | 115 | 18.49 | 25.76 | **27.14** | +8.65 |

## 4. Phân tích định tính 20 câu mẫu đại diện theo độ dài nguồn

> Các câu dưới đây được chọn từ tập Test (`tst2013`) theo 3 mức độ dài và các tình huống cải thiện/lỗi tiêu biểu để phục vụ mục **Error Analysis** trong báo cáo ACL.

### Mẫu 01 — Ngắn (<15 từ) — Dịch tốt (Dòng gốc #96, 6 từ)
- **Nguồn (EN):** Remi knows what love is .
- **Tham chiếu (Ref):** Remi biết tình yêu là gì .
- **Transformer Greedy** *(sBLEU: 100.00)*: Remi biết tình yêu là gì .
- **Transformer Beam4** *(sBLEU: 100.00, +0.00)*: Remi biết tình yêu là gì .
- **Seq2seq LSTM** *(sBLEU: 16.52)*: Mimi biết điều gì tình yêu .

### Mẫu 02 — Ngắn (<15 từ) — Dịch tốt (Dòng gốc #106, 7 từ)
- **Nguồn (EN):** But most people don &apos;t agree .
- **Tham chiếu (Ref):** Nhưng hầu hết mọi người không đồng ý .
- **Transformer Greedy** *(sBLEU: 100.00)*: Nhưng hầu hết mọi người không đồng ý .
- **Transformer Beam4** *(sBLEU: 100.00, +0.00)*: Nhưng hầu hết mọi người không đồng ý .
- **Seq2seq LSTM** *(sBLEU: 100.00)*: Nhưng hầu hết mọi người không đồng ý .

### Mẫu 03 — Ngắn (<15 từ) — Lỗi/khó (Dòng gốc #775, 7 từ)
- **Nguồn (EN):** It &apos;s much better than that .
- **Tham chiếu (Ref):** Hơn mức đó nhiều chứ
- **Transformer Greedy** *(sBLEU: 0.00)*: Nó tốt hơn thế .
- **Transformer Beam4** *(sBLEU: 0.00, +0.00)*: Nó tốt hơn thế .
- **Seq2seq LSTM** *(sBLEU: 0.00)*: Tốt hơn thế .

### Mẫu 04 — Ngắn (<15 từ) — Lỗi/khó (Dòng gốc #874, 11 từ)
- **Nguồn (EN):** We gotta flip the script on what a gangsta is .
- **Tham chiếu (Ref):** Ta sẽ thay đổi khái niệm về găngxtơ .
- **Transformer Greedy** *(sBLEU: 3.13)*: Chúng ta phải lật ngược bản ghi hình về một thiên hà là gì .
- **Transformer Beam4** *(sBLEU: 2.63, -0.50)*: Chúng ta phải lật lại bản ghi chép của một thiên hà là gì .
- **Seq2seq LSTM** *(sBLEU: 3.67)*: Chúng ta phải lật ngược lại bản đồ về một cái gạch .

### Mẫu 05 — Trung bình (15–30 từ) — Beam4 sửa lỗi Greedy (Dòng gốc #1250, 21 từ)
- **Nguồn (EN):** I remember looking into their tired , bloodshot eyes , for many of them had been underground for 72 hours .
- **Tham chiếu (Ref):** Tôi vẫn nhớ khi nhìn vào đôi mắt đỏ quạch , mệt mỏi của họ vì nhiều người đã ở dưới lòng đất tới 72 giờ .
- **Transformer Greedy** *(sBLEU: 8.26)*: Tôi nhớ là nhìn vào mắt họ , chụp máu , trong số đó đã bị ảnh hưởng dưới lòng đất trong 72 tiếng .
- **Transformer Beam4** *(sBLEU: 34.93, +26.67)*: Tôi nhớ khi nhìn vào đôi mắt của họ , chụp máu , trong nhiều người trong số họ đã ở dưới lòng đất trong 72 tiếng .
- **Seq2seq LSTM** *(sBLEU: 11.36)*: Tôi nhớ mình nhìn vào mắt , mệt mỏi , trong nhiều người đã từng sống dưới đất 72 tiếng .

### Mẫu 06 — Trung bình (15–30 từ) — Beam4 sửa lỗi Greedy (Dòng gốc #873, 15 từ)
- **Nguồn (EN):** So I want us all to become ecolutionary renegades , gangstas , gangsta gardeners .
- **Tham chiếu (Ref):** Tôi muốn tất cả chúng ta trở thành những kẻ nổi loạn xanh hoá , những thợ làm vườn găngxtơ .
- **Transformer Greedy** *(sBLEU: 16.65)*: Tôi muốn chúng ta trở thành kẻ thù , những người lạ , những người xa lạ .
- **Transformer Beam4** *(sBLEU: 37.45, +20.80)*: Tôi muốn tất cả chúng ta trở thành kẻ thù tiến hoá , gangstas , gangsta .
- **Seq2seq LSTM** *(sBLEU: 27.33)*: Tôi muốn chúng ta trở thành những kẻ thù , sự sặc sạo , găng tay , thợ gác .

### Mẫu 07 — Trung bình (15–30 từ) — Beam4 sửa lỗi Greedy (Dòng gốc #658, 17 từ)
- **Nguồn (EN):** And I hope what you &apos;re seeing is that these pictures are not pictures of me .
- **Tham chiếu (Ref):** Tôi mong rằng bạn nhìn ra được -- những bức ảnh trên không phải là hình ảnh của tôi .
- **Transformer Greedy** *(sBLEU: 19.51)*: Và tôi hy vọng những gì bạn đang thấy là những bức ảnh này không phải là những bức ảnh của tôi .
- **Transformer Beam4** *(sBLEU: 38.31, +18.79)*: Và tôi hy vọng những gì bạn đang thấy là những bức ảnh này không phải là hình ảnh của tôi .
- **Seq2seq LSTM** *(sBLEU: 10.38)*: Và tôi hy vọng những gì bạn đang thấy là những bức ảnh này không ảnh hưởng tới tôi .

### Mẫu 08 — Trung bình (15–30 từ) — Dịch tốt (Dòng gốc #865, 16 từ)
- **Nguồn (EN):** Now this is one of my plans . This is what I want to do .
- **Tham chiếu (Ref):** Đây là một trong những kế hoạch của tôi . Đây là điều mà tôi muốn làm .
- **Transformer Greedy** *(sBLEU: 84.28)*: Đây là một trong những kế hoạch của tôi . Đây là điều tôi muốn làm .
- **Transformer Beam4** *(sBLEU: 84.28, +0.00)*: Đây là một trong những kế hoạch của tôi . Đây là điều tôi muốn làm .
- **Seq2seq LSTM** *(sBLEU: 84.28)*: Đây là một trong những kế hoạch của tôi . Đây là điều tôi muốn làm .

### Mẫu 09 — Trung bình (15–30 từ) — Còn lỗi (Dòng gốc #445, 24 từ)
- **Nguồn (EN):** Because in the mean time , the German Constitutional Court ruled that the implementation of this E.U. directive into German law was unconstitutional .
- **Tham chiếu (Ref):** Bởi vì tại thời điểm đó , toà án hiến pháp liên bang đã quy định rằng chỉ thị của Uỷ ban châu Âu này không có hiệu lực trong hệ thống hiến pháp của nước Đức
- **Transformer Greedy** *(sBLEU: 3.05)*: Bởi vì trong thời gian nghĩa là , luật sư Đức Đạo luật đã dẫn dắt sự kiện của E.U. hướng dẫn của luật lệ Đức là không hợp pháp .
- **Transformer Beam4** *(sBLEU: 3.71, +0.66)*: Bởi vì trong thời gian nghĩa là , luật sư Đức Đạo luật đã dẫn dắt sự tham gia của E.U. hướng dẫn vào luật pháp của Đức là không hợp pháp .
- **Seq2seq LSTM** *(sBLEU: 3.05)*: Bởi vì trong thời gian có nghĩa là chiến dịch Conneclitan đã giải phóng sự kết thúc của E.Uhua và đạo luật của Đức về Đức man là không hợp pháp .

### Mẫu 10 — Trung bình (15–30 từ) — Còn lỗi (Dòng gốc #943, 16 từ)
- **Nguồn (EN):** We &apos;re going to cheer you on every step of the way , my friend .
- **Tham chiếu (Ref):** Chúng tôi sẽ cỗ vũ cháu trên con đường cháu đi , anh bạn nhỏ .
- **Transformer Greedy** *(sBLEU: 11.33)*: Chúng tôi sẽ gian lận các bạn trên mọi bước , bạn tôi .
- **Transformer Beam4** *(sBLEU: 4.00, -7.33)*: Chúng ta sẽ gian lận các bạn trên mọi bước , bạn của tôi .
- **Seq2seq LSTM** *(sBLEU: 3.85)*: Chúng ta sẽ tới gian cho các bạn một bước , cách bạn tôi .

### Mẫu 11 — Dài (>30 từ) — Beam4 cải thiện rõ (Dòng gốc #298, 32 từ)
- **Nguồn (EN):** More recently , if you &apos;ve been following the Kenyan press — — these are the attributes that they associated the Kenyan MPs with . But I want to challenge that .
- **Tham chiếu (Ref):** Gần đây hơn , nếu bạn đang theo dõi tin tức ở Kenya ---- đây là những thuộc tính đặc trưng mà gắn kết với những quân cảnh Keya . Nhưng tôi muốn phản kháng lại điều đó
- **Transformer Greedy** *(sBLEU: 8.04)*: Gần đây , nếu bạn đã theo dõi báo chí Kenyan - đây là những đặc tính mà họ liên hệ tới những MPs của Kenyan .
- **Transformer Beam4** *(sBLEU: 25.13, +17.08)*: Gần đây , nếu bạn đang theo dõi báo chí Kenyan - đây là những đặc tính mà họ liên hệ tới những MPs của Kenyan . Nhưng tôi muốn thách thức điều đó .
- **Seq2seq LSTM** *(sBLEU: 4.89)*: Gần đây , nếu bạn đã theo sau báo chí Kenya -- những người thuộc những người thuộc họ chơi nhạc Kenyan .

### Mẫu 12 — Dài (>30 từ) — Beam4 cải thiện rõ (Dòng gốc #676, 38 từ)
- **Nguồn (EN):** you just need to meet a group of models , because they have the thinnest thighs and the shiniest hair and the coolest clothes , and they &apos;re the most physically insecure women probably on the planet .
- **Tham chiếu (Ref):** Bạn chỉ cần gặp gỡ một nhóm người mẫu , vì họ có đôi chân thon nhất , bộ tóc óng ả nhất và mặc những bộ đồ đẹp nhất , và họ có thể là những người phụ nữ bất an nhất trên hành tinh này .
- **Transformer Greedy** *(sBLEU: 14.84)*: Bạn chỉ cần gặp một nhóm mô hình , bởi vì họ có những người tưởng tượng và mái tóc vàng và bộ áo vàng , và họ là những người duy nhất trong lĩnh vực vật lý nhất có thể trên hành tinh .
- **Transformer Beam4** *(sBLEU: 31.67, +16.83)*: Bạn chỉ cần gặp một nhóm mô hình , bởi vì họ có những người già cỗi và mái tóc vàng và bộ quần áo nấu nướng nhất , và họ là những người phụ nữ hoàn toàn không an toàn nhất trên hành tinh này .
- **Seq2seq LSTM** *(sBLEU: 20.92)*: Bạn chỉ cần gặp một nhóm các mô hình , bởi vì họ có những người khoẻ mạnh và tóc tóc và lông mỡ nhất , và những người đồng hồ nhất định , và họ là những người phụ nữ đa đảng nhất định nhất trên đời .

### Mẫu 13 — Dài (>30 từ) — Giữ ngữ cảnh tốt (Dòng gốc #1155, 33 từ)
- **Nguồn (EN):** We started talking about slavery , and really , I started learning about slavery , for I had certainly known it existed in the world , but not to such a degree .
- **Tham chiếu (Ref):** Chúng tôi bắt đầu nói về nô lệ , và thực sự , tôi bắt đầu tìm hiểu về nô lệ vì tôi đã biết chắc rằng nó tồn tại trên thế giới , nhưng không đến mức đó .
- **Transformer Greedy** *(sBLEU: 56.98)*: Chúng tôi bắt đầu nói về nô lệ , và thực sự , tôi bắt đầu học về nô lệ , vì tôi đã biết nó tồn tại trên thế giới thiệu nó , nhưng không phải với một mức độ như vậy .
- **Transformer Beam4** *(sBLEU: 64.22, +7.25)*: Chúng tôi bắt đầu nói về nô lệ , và thực sự , tôi bắt đầu học về nô lệ , vì tôi đã biết nó tồn tại trên thế giới , nhưng không phải với một mức độ như vậy .
- **Seq2seq LSTM** *(sBLEU: 54.72)*: Chúng tôi bắt đầu bàn về nô lệ , và thực sự , tôi bắt đầu học về nô lệ , cho tôi chắc chắn nó tồn tại trên thế giới , nhưng không phải là một tấm bằng .

### Mẫu 14 — Dài (>30 từ) — Giữ ngữ cảnh tốt (Dòng gốc #489, 33 từ)
- **Nguồn (EN):** So , in the future , every time you use your mobile phone , let it be a reminder to you that you have to fight for self-determination in the digital age .
- **Tham chiếu (Ref):** Như vậy , trong tương lai , mỗi khi bạn sử dụng chiếc điện thoại của mình hãy để nó nhắc nhở bạn rằng bạn phải đấu tranh cho sự tự chủ cá nhân trong thời đại số này .
- **Transformer Greedy** *(sBLEU: 45.43)*: Vì vậy , trong tương lai , mỗi khi bạn sử dụng điện thoại di động , hãy nhắc nhở bạn rằng bạn phải đấu tranh để tự quyết định trong điện thoại số .
- **Transformer Beam4** *(sBLEU: 57.72, +12.30)*: Vì vậy , trong tương lai , mỗi khi bạn sử dụng điện thoại di động , hãy nhắc nhở bạn rằng bạn phải đấu tranh cho sự tự quyết định trong thời đại số .
- **Seq2seq LSTM** *(sBLEU: 20.62)*: Tương tự trong mỗi thời gian , sử dụng điện thoại di động của mình , để nó trở thành một nhắc kiến cho bạn rằng bạn phải đấu tranh với sự tự quyết định trong thời đại kỹ thuật số .

### Mẫu 15 — Dài (>30 từ) — Mất thông tin / sai nghĩa (Dòng gốc #1240, 31 từ)
- **Nguồn (EN):** Driving down a road in Ghana with partners of Free the Slaves , a fellow abolitionist on a moped suddenly sped up to our cruiser and tapped on the window .
- **Tham chiếu (Ref):** Lái xe trên đường ở Ghana , cũng những đồng nghiệp trong tổ chức Giải phóng Nô lệ , 1 anh bạn thuộc những người theo chủ nghĩa bãi nô đi xe gắn máy bất ngờ tăng tốc lên ngang xe chúng tôi và gõ vào cửa kính .
- **Transformer Greedy** *(sBLEU: 3.76)*: Drive xuống một con đường ở Ghana với các bạn của Forte , một người được phong phú trên một chiếc xe bị đột nhiên bị bỗng dưng tụ lại trên cửa sổ và nhét trên cửa sổ .
- **Transformer Beam4** *(sBLEU: 3.38, -0.38)*: Đi xuống một con đường ở Ghana với các đối tác của Fashves , một người được bán trên một chiếc xe bị đột nhiên chạy lên trên cửa sổ .
- **Seq2seq LSTM** *(sBLEU: 4.39)*: Khi đi xuống một đường ở Ghana với các đối tác của Free , Fulbia , một người đồng nghiệp đã bị bẫy bẫy một cái bẫy bẫy lên cửa sổ và cào lên trên cửa sổ .

### Mẫu 16 — Dài (>30 từ) — Mất thông tin / sai nghĩa (Dòng gốc #151, 45 từ)
- **Nguồn (EN):** Due to weathering , due to U.V. light , due to oxidation , this binder , this bitumen , the glue between the aggregates is going to shrink , and if it shrinks , it gets micro-cracks , and it delaminates from the aggregates .
- **Tham chiếu (Ref):** Dưới tác động của thời tiết , bức xạ mặt trời , tình trạng oxy hoá chất nhựa này , nhựa bitum này chất keo dính giữa các khối kết tập này sẽ co lại , và nếu co lại , nó sẽ có những khe nứt cực nhỏ. rồi tróc ra khỏi các khối kết tập .
- **Transformer Greedy** *(sBLEU: 5.41)*: Nhờ đến nhiệt độ , do Vô Vô Vô Cùng , do khí oxi , người cay đắng , đồng hồ giữa các đồng hồ sẽ nhấm mực , và nếu nó nhét , nó sẽ bị vỡ , và nó sẽ bị vỡ ra khỏi những con vi khuẩn .
- **Transformer Beam4** *(sBLEU: 4.95, -0.45)*: Due để nhấn mạnh , vì ánh sáng , vì khí oxi , binder này , đồng hồ này , chất keo này , keo keo giữa các đồng đội sẽ nhét lên và nếu nó nhét , nó sẽ bị vỡ , và nó sẽ trì hoãn từ các đồng tính .
- **Seq2seq LSTM** *(sBLEU: 4.19)*: Due để kết thúc , do đó , Đức đến Đức . Lời kêu gọi khí oxy , cái này , và những người này có thể đóng băng , và nếu có vết nứt , nó có thể nén nó , nó có thể nén nó lên từ sự phát triển .

### Mẫu 17 — Từ hiếm / Subword BPE — Thử thách ngữ nghĩa (Dòng gốc #339, 14 từ)
- **Nguồn (EN):** My father was listening to BBC News on his small , gray radio .
- **Tham chiếu (Ref):** Bố tôi lúc ấy đang nghe tin tức BBC trên chiếc radio màu xám nhỏ của ông ấy
- **Transformer Greedy** *(sBLEU: 9.90)*: Cha tôi nghe BC News trên đài phát thanh nhỏ của ông , xám .
- **Transformer Beam4** *(sBLEU: 3.14, -6.75)*: Cha tôi đã lắng nghe BBC News trên đài phát thanh nhỏ .
- **Seq2seq LSTM** *(sBLEU: 5.22)*: Bố tôi là nghe BBC News trên radio , radio .

### Mẫu 18 — Từ hiếm / Subword BPE — Thử thách ngữ nghĩa (Dòng gốc #32, 14 từ)
- **Nguồn (EN):** I was so scared , I thought my heart was going to explode .
- **Tham chiếu (Ref):** Tôi đã vô cùng sợ hãi , và có cảm giác như tim mình sắp nổ tung .
- **Transformer Greedy** *(sBLEU: 9.45)*: Tôi sợ hãi , tôi nghĩ trái tim của tôi sẽ khám phá .
- **Transformer Beam4** *(sBLEU: 3.19, -6.26)*: Tôi rất sợ , tôi nghĩ trái tim của tôi sẽ khám phá .
- **Seq2seq LSTM** *(sBLEU: 14.95)*: Tôi rất sợ hãi , tôi nghĩ rằng trái tim của mình sẽ nổ tung .

### Mẫu 19 — Từ hiếm / Subword BPE — Beam4 cải thiện (Dòng gốc #892, 13 từ)
- **Nguồn (EN):** It &apos;s one of the six lions which were killed in Nairobi .
- **Tham chiếu (Ref):** Đây là một trong sáu con sư tử đã bị giết ở Nairobi .
- **Transformer Greedy** *(sBLEU: 15.61)*: Đó là một trong 6 sư tử vong do Nairobi .
- **Transformer Beam4** *(sBLEU: 62.07, +46.46)*: Đó là một trong 6 sư tử đã bị giết ở Nairobi .
- **Seq2seq LSTM** *(sBLEU: 22.36)*: Đó là một trong số 6 con sư tử bị giết chết Nairobi .

### Mẫu 20 — Từ hiếm / Subword BPE — Beam4 cải thiện (Dòng gốc #19, 14 từ)
- **Nguồn (EN):** This is a satellite picture showing North Korea at night compared to neighbors .
- **Tham chiếu (Ref):** Đây là một bức ảnh từ vệ tinh chụp Bắc Triều Tiên vào ban đêm trong tương quan với các nước xung quanh .
- **Transformer Greedy** *(sBLEU: 10.51)*: Đây là bức ảnh vệ tinh cho thấy Bắc Triều Tiên ở trong đêm so với hàng xóm .
- **Transformer Beam4** *(sBLEU: 37.74, +27.23)*: Đây là một bức ảnh vệ tinh cho thấy Bắc Triều Tiên vào ban đêm so với hàng xóm .
- **Seq2seq LSTM** *(sBLEU: 7.52)*: Đây là bức ảnh vệ tinh cho thấy Bắc Triều Tối vào đêm đã so với các nhà hàng xóm .

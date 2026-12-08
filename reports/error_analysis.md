# Phân tích lỗi & Đánh giá theo độ dài câu — Tập Test (tst2013)

Tổng số câu kiểm thử: **1268** câu (`data/processed/test.en` vs `data/references/test.vi`).

## 1. Tổng quan SacreBLEU trên toàn tập Test

| Mô hình / Giải mã | SacreBLEU | Brevity Penalty (BP) | Số token dịch / tham chiếu |
|---|---:|---:|---:|
| Seq2seq LSTM + Attention | **21.29** | 0.9760 | 32,939 / 33,738 |
| Seq2seq (Beam k=4) | **23.00** | 0.9666 | 32,631 / 33,738 |
| Transformer (Greedy) | **27.30** | 0.9704 | 32,755 / 33,738 |
| Transformer (Beam k=4) | **27.96** | 0.9700 | 32,742 / 33,738 |

## 2. Phân tích BLEU theo 3 nhóm độ dài câu nguồn

| Nhóm độ dài | Số câu | Seq2seq Greedy | Seq2seq Beam4 | Transformer Greedy | Transformer Beam4 | Chênh lệch (Tr-Beam4 - Seq-Beam4) |
|---|---:|---:|---:|---:|---:|---:|
| Ngắn (<15 từ) | 485 | 22.73 | 24.27 | 28.02 | **28.76** | +4.49 |
| Trung bình (15–30 từ) | 530 | 21.87 | 23.18 | 27.59 | **28.25** | +5.07 |
| Dài (>30 từ) | 253 | 19.89 | 22.37 | 26.73 | **27.41** | +5.04 |

## 3. Phân tích chi tiết theo 5 khoảng độ dài câu nguồn

| Khoảng độ dài | Số câu | Seq2seq Greedy | Seq2seq Beam4 | Transformer Greedy | Transformer Beam4 | Chênh lệch (Tr-Beam4 - Seq-Beam4) |
|---|---:|---:|---:|---:|---:|---:|
| 1–10 từ | 292 | 21.98 | 23.48 | 28.54 | **28.76** | +5.28 |
| 11–20 từ | 445 | 23.37 | 24.65 | 28.26 | **28.87** | +4.22 |
| 21–30 từ | 278 | 20.88 | 22.31 | 26.94 | **27.81** | +5.50 |
| 31–40 từ | 138 | 21.13 | 23.29 | 27.06 | **27.77** | +4.48 |
| >40 từ | 115 | 18.49 | 21.54 | 26.48 | **27.13** | +5.59 |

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

### Mẫu 04 — Ngắn (<15 từ) — Lỗi/khó (Dòng gốc #874, 11 từ)
- **Nguồn (EN):** We gotta flip the script on what a gangsta is .
- **Tham chiếu (Ref):** Ta sẽ thay đổi khái niệm về găngxtơ .
- **Seq2seq Greedy** *(sBLEU: 3.67)*: Chúng ta phải lật ngược lại bản đồ về một cái gạch .
- **Seq2seq Beam4** *(sBLEU: 3.75)*: Chúng ta phải lật ngược lưỡi lên một cái gạch .
- **Transformer Greedy** *(sBLEU: 3.13)*: Chúng ta phải lật ngược bản ghi hình về một thiên hà là gì .
- **Transformer Beam4** *(sBLEU: 2.63, -0.50)*: Chúng ta phải lật lại bản ghi chép của một thiên hà là gì .

### Mẫu 05 — Trung bình (15–30 từ) — Beam4 sửa lỗi Greedy (Dòng gốc #1250, 21 từ)
- **Nguồn (EN):** I remember looking into their tired , bloodshot eyes , for many of them had been underground for 72 hours .
- **Tham chiếu (Ref):** Tôi vẫn nhớ khi nhìn vào đôi mắt đỏ quạch , mệt mỏi của họ vì nhiều người đã ở dưới lòng đất tới 72 giờ .
- **Seq2seq Greedy** *(sBLEU: 11.36)*: Tôi nhớ mình nhìn vào mắt , mệt mỏi , trong nhiều người đã từng sống dưới đất 72 tiếng .
- **Seq2seq Beam4** *(sBLEU: 17.92)*: Tôi nhớ mình nhìn vào những đôi mắt mệt mỏi của họ , cho nhiều người trong số họ đã làm ngầm dưới 72 giờ .
- **Transformer Greedy** *(sBLEU: 8.26)*: Tôi nhớ là nhìn vào mắt họ , chụp máu , trong số đó đã bị ảnh hưởng dưới lòng đất trong 72 tiếng .
- **Transformer Beam4** *(sBLEU: 34.93, +26.67)*: Tôi nhớ khi nhìn vào đôi mắt của họ , chụp máu , trong nhiều người trong số họ đã ở dưới lòng đất trong 72 tiếng .

### Mẫu 06 — Trung bình (15–30 từ) — Beam4 sửa lỗi Greedy (Dòng gốc #477, 29 từ)
- **Nguồn (EN):** Like I said at the beginning , imagine that all those people on the streets of Berlin in autumn of 1989 had a mobile phone in their pocket .
- **Tham chiếu (Ref):** Như tôi đã nói khi bắt đầu , hãy tưởng tượng nếu tất cả những người này trên đường phố Berlin mùa thu năm 1989 có một chiếc điện thoại di động trong túi .
- **Seq2seq Greedy** *(sBLEU: 42.96)*: Như tôi đã nói lúc đầu , tưởng tượng rằng tất cả những người trên đường phố Berlin trong mùa hè 1989 có một điện thoại di động trong túi .
- **Seq2seq Beam4** *(sBLEU: 53.62)*: Như tôi đã nói lúc đầu , hãy tưởng tượng rằng tất cả những người trên đường phố Berlin trong mùa hè 1989 là một chiếc điện thoại di động trong túi .
- **Transformer Greedy** *(sBLEU: 31.49)*: Như tôi đã nói lúc đầu , hãy tưởng tượng rằng tất cả những người trên đường phố Berlin ở tuổi tác của Berlin ở trong túi của họ .
- **Transformer Beam4** *(sBLEU: 56.02, +24.53)*: Như tôi đã nói ngay lúc đầu , hãy tưởng tượng rằng tất cả những người trên đường phố Berlin ở nhà tù năm 1989 có một chiếc điện thoại di động trong túi của họ .

### Mẫu 07 — Trung bình (15–30 từ) — Beam4 sửa lỗi Greedy (Dòng gốc #873, 15 từ)
- **Nguồn (EN):** So I want us all to become ecolutionary renegades , gangstas , gangsta gardeners .
- **Tham chiếu (Ref):** Tôi muốn tất cả chúng ta trở thành những kẻ nổi loạn xanh hoá , những thợ làm vườn găngxtơ .
- **Seq2seq Greedy** *(sBLEU: 27.33)*: Tôi muốn chúng ta trở thành những kẻ thù , sự sặc sạo , găng tay , thợ gác .
- **Seq2seq Beam4** *(sBLEU: 15.01)*: Vì vậy , tôi muốn chúng ta đều trở thành những kẻ thù nghịch nguyệt , găng tay .
- **Transformer Greedy** *(sBLEU: 16.65)*: Tôi muốn chúng ta trở thành kẻ thù , những người lạ , những người xa lạ .
- **Transformer Beam4** *(sBLEU: 37.45, +20.80)*: Tôi muốn tất cả chúng ta trở thành kẻ thù tiến hoá , gangstas , gangsta .

### Mẫu 08 — Trung bình (15–30 từ) — Dịch tốt (Dòng gốc #865, 16 từ)
- **Nguồn (EN):** Now this is one of my plans . This is what I want to do .
- **Tham chiếu (Ref):** Đây là một trong những kế hoạch của tôi . Đây là điều mà tôi muốn làm .
- **Seq2seq Greedy** *(sBLEU: 84.28)*: Đây là một trong những kế hoạch của tôi . Đây là điều tôi muốn làm .
- **Seq2seq Beam4** *(sBLEU: 84.28)*: Đây là một trong những kế hoạch của tôi . Đây là điều tôi muốn làm .
- **Transformer Greedy** *(sBLEU: 84.28)*: Đây là một trong những kế hoạch của tôi . Đây là điều tôi muốn làm .
- **Transformer Beam4** *(sBLEU: 84.28, +0.00)*: Đây là một trong những kế hoạch của tôi . Đây là điều tôi muốn làm .

### Mẫu 09 — Trung bình (15–30 từ) — Còn lỗi (Dòng gốc #445, 24 từ)
- **Nguồn (EN):** Because in the mean time , the German Constitutional Court ruled that the implementation of this E.U. directive into German law was unconstitutional .
- **Tham chiếu (Ref):** Bởi vì tại thời điểm đó , toà án hiến pháp liên bang đã quy định rằng chỉ thị của Uỷ ban châu Âu này không có hiệu lực trong hệ thống hiến pháp của nước Đức
- **Seq2seq Greedy** *(sBLEU: 3.05)*: Bởi vì trong thời gian có nghĩa là chiến dịch Conneclitan đã giải phóng sự kết thúc của E.Uhua và đạo luật của Đức về Đức man là không hợp pháp .
- **Seq2seq Beam4** *(sBLEU: 2.98)*: Bởi vì trong thời gian có nghĩa là chiến dịch Conneclitan giải quyết điều luật của E.U. Phương trình chuyển đổi của đạo luật của Đức người là không hợp pháp .
- **Transformer Greedy** *(sBLEU: 3.05)*: Bởi vì trong thời gian nghĩa là , luật sư Đức Đạo luật đã dẫn dắt sự kiện của E.U. hướng dẫn của luật lệ Đức là không hợp pháp .
- **Transformer Beam4** *(sBLEU: 3.71, +0.66)*: Bởi vì trong thời gian nghĩa là , luật sư Đức Đạo luật đã dẫn dắt sự tham gia của E.U. hướng dẫn vào luật pháp của Đức là không hợp pháp .

### Mẫu 10 — Trung bình (15–30 từ) — Còn lỗi (Dòng gốc #943, 16 từ)
- **Nguồn (EN):** We &apos;re going to cheer you on every step of the way , my friend .
- **Tham chiếu (Ref):** Chúng tôi sẽ cỗ vũ cháu trên con đường cháu đi , anh bạn nhỏ .
- **Seq2seq Greedy** *(sBLEU: 3.85)*: Chúng ta sẽ tới gian cho các bạn một bước , cách bạn tôi .
- **Seq2seq Beam4** *(sBLEU: 3.85)*: Chúng ta sẽ lừa dối các bạn mỗi ngày , bạn bè của tôi .
- **Transformer Greedy** *(sBLEU: 11.33)*: Chúng tôi sẽ gian lận các bạn trên mọi bước , bạn tôi .
- **Transformer Beam4** *(sBLEU: 4.00, -7.33)*: Chúng ta sẽ gian lận các bạn trên mọi bước , bạn của tôi .

### Mẫu 11 — Dài (>30 từ) — Beam4 cải thiện rõ (Dòng gốc #693, 34 từ)
- **Nguồn (EN):** I live near this house , and I thought about how I could make it a nicer space for my neighborhood , and I also thought about something that changed my life forever .
- **Tham chiếu (Ref):** Tôi sống gần căn nhà này , và tôi nghĩ làm sao tôi có thể làm nó trở thành nơi đẹp hơn cho khu dân cư của tôi , và tôi cũng nghĩ về một thứ gì đó có thể thay đổi cuộc đời tôi mãi mãi .
- **Seq2seq Greedy** *(sBLEU: 29.31)*: Tôi sống gần nhà nhà , và tôi nghĩ về việc làm thế nào để tạo ra một không gian cho khu vực của tôi , và tôi cũng nghĩ về điều gì đó thay đổi cuộc sống của tôi vĩnh viễn mãi mãi .
- **Seq2seq Beam4** *(sBLEU: 36.33)*: Tôi sống gần nhà này , và tôi nghĩ về làm cách nào tôi có thể tạo ra một không gian tuyệt vời cho khu phố của tôi , và tôi cũng nghĩ về điều gì đó thay đổi cuộc sống của tôi vĩnh viễn mãi mãi .
- **Transformer Greedy** *(sBLEU: 40.85)*: Tôi sống gần nhà này , và tôi nghĩ về việc làm thế nào để làm nó trở nên tốt hơn cho khu phố của tôi , và tôi cũng nghĩ về một điều đã thay đổi cuộc sống của tôi mãi mãi .
- **Transformer Beam4** *(sBLEU: 54.73, +13.88)*: Tôi sống gần nhà này , và tôi nghĩ về cách tôi có thể làm cho nó trở thành một không gian đẹp hơn cho khu dân cư của tôi , và tôi cũng nghĩ về điều gì đó đã thay đổi cuộc sống của tôi mãi mãi .

### Mẫu 12 — Dài (>30 từ) — Beam4 cải thiện rõ (Dòng gốc #729, 37 từ)
- **Nguồn (EN):** Now , sadly , neurological disorders such as Parkinson &apos;s disease gradually destroy this extraordinary ability , as it is doing to my friend Jan Stripling , who was a virtuoso ballet dancer in his time .
- **Tham chiếu (Ref):** Thật đáng buồn , rối loạn thần kinh như bệnh Parkinson dần dần phá huỷ khả năng đặc biệt này , như điều đang xảy đến cho bạn tôi Jan Stripling , người mà một thời , đã từng một nghệ sĩ ba lê bậc thầy .
- **Seq2seq Greedy** *(sBLEU: 9.69)*: Bây giờ , những kẻ rối loạn thần kinh thần kinh như là bệnh Parkinson &apos;s tệ hại đột phá về việc bạn của tôi , và nó là làm cho bạn của Jan Striing , người đã nữ múa .
- **Seq2seq Beam4** *(sBLEU: 8.88)*: Bây giờ , các rối loạn thần kinh thần kinh gây ra bệnh Alzheimer Parkinson đã phá huỷ những khả năng phi thường , như là làm chuyện với người bạn của Jan Stading , người đàn ông nữ vũ đạo đức tính nữ .
- **Transformer Greedy** *(sBLEU: 7.36)*: Thật buồn , những người khuyết tật thần kinh như Parkinson đã huỷ hoại khả năng này , như là việc làm với bạn Jan Striing , một người đồng nghiệp đại học của ông ấy trong thời gian của ông ấy .
- **Transformer Beam4** *(sBLEU: 20.60, +13.24)*: Hiện nay , những người bị rối loạn thần kinh như bệnh Parkinson đã huỷ hoại khả năng phi thường này , như đang làm với bạn Jan Stripling , một người đàn ông vũ công nghệ cao trong thời gian ông ấy .

### Mẫu 13 — Dài (>30 từ) — Giữ ngữ cảnh tốt (Dòng gốc #1155, 33 từ)
- **Nguồn (EN):** We started talking about slavery , and really , I started learning about slavery , for I had certainly known it existed in the world , but not to such a degree .
- **Tham chiếu (Ref):** Chúng tôi bắt đầu nói về nô lệ , và thực sự , tôi bắt đầu tìm hiểu về nô lệ vì tôi đã biết chắc rằng nó tồn tại trên thế giới , nhưng không đến mức đó .
- **Seq2seq Greedy** *(sBLEU: 54.72)*: Chúng tôi bắt đầu bàn về nô lệ , và thực sự , tôi bắt đầu học về nô lệ , cho tôi chắc chắn nó tồn tại trên thế giới , nhưng không phải là một tấm bằng .
- **Seq2seq Beam4** *(sBLEU: 57.41)*: Chúng tôi bắt đầu bàn về nô lệ , và thực sự , tôi bắt đầu học về nô lệ , vì tôi chắc chắn rằng nó tồn tại trên thế giới , nhưng không phải với một mức độ .
- **Transformer Greedy** *(sBLEU: 64.22)*: Chúng tôi bắt đầu nói về nô lệ , và thực sự , tôi bắt đầu học về nô lệ , vì tôi đã biết nó tồn tại trên thế giới , nhưng không phải với một mức độ như vậy .
- **Transformer Beam4** *(sBLEU: 64.22, +0.00)*: Chúng tôi bắt đầu nói về nô lệ , và thực sự , tôi bắt đầu học về nô lệ , vì tôi đã biết nó tồn tại trên thế giới , nhưng không phải với một mức độ như vậy .

### Mẫu 14 — Dài (>30 từ) — Giữ ngữ cảnh tốt (Dòng gốc #489, 33 từ)
- **Nguồn (EN):** So , in the future , every time you use your mobile phone , let it be a reminder to you that you have to fight for self-determination in the digital age .
- **Tham chiếu (Ref):** Như vậy , trong tương lai , mỗi khi bạn sử dụng chiếc điện thoại của mình hãy để nó nhắc nhở bạn rằng bạn phải đấu tranh cho sự tự chủ cá nhân trong thời đại số này .
- **Seq2seq Greedy** *(sBLEU: 20.62)*: Tương tự trong mỗi thời gian , sử dụng điện thoại di động của mình , để nó trở thành một nhắc kiến cho bạn rằng bạn phải đấu tranh với sự tự quyết định trong thời đại kỹ thuật số .
- **Seq2seq Beam4** *(sBLEU: 43.07)*: Trong tương lai , mỗi khi bạn sử dụng điện thoại di động của mình , để nó trở thành một nhắc kiến cho bạn rằng bạn phải đấu tranh cho sự tự quyết định trong thời đại kỹ thuật số .
- **Transformer Greedy** *(sBLEU: 50.52)*: Vì vậy , trong tương lai , mỗi khi bạn sử dụng điện thoại di động , hãy nhắc nhở bạn rằng bạn phải đấu tranh để tự quyết định trong thời đại số .
- **Transformer Beam4** *(sBLEU: 57.72, +7.21)*: Vì vậy , trong tương lai , mỗi khi bạn sử dụng điện thoại di động , hãy nhắc nhở bạn rằng bạn phải đấu tranh cho sự tự quyết định trong thời đại số .

### Mẫu 15 — Dài (>30 từ) — Mất thông tin / sai nghĩa (Dòng gốc #1240, 31 từ)
- **Nguồn (EN):** Driving down a road in Ghana with partners of Free the Slaves , a fellow abolitionist on a moped suddenly sped up to our cruiser and tapped on the window .
- **Tham chiếu (Ref):** Lái xe trên đường ở Ghana , cũng những đồng nghiệp trong tổ chức Giải phóng Nô lệ , 1 anh bạn thuộc những người theo chủ nghĩa bãi nô đi xe gắn máy bất ngờ tăng tốc lên ngang xe chúng tôi và gõ vào cửa kính .
- **Seq2seq Greedy** *(sBLEU: 4.39)*: Khi đi xuống một đường ở Ghana với các đối tác của Free , Fulbia , một người đồng nghiệp đã bị bẫy bẫy một cái bẫy bẫy lên cửa sổ và cào lên trên cửa sổ .
- **Seq2seq Beam4** *(sBLEU: 2.28)*: Khi đi theo một đường kẻ ở Ghana với Free Slaves , một đồng nghiệp của ông đã bị phá huỷ một cách đột quỵ với cái bồn cát .
- **Transformer Greedy** *(sBLEU: 4.16)*: Drive xuống một con đường ở Ghana với các bạn của Forte , một người được phong phú trên một chiếc xe bị đột nhiên bị bám vào cái nút và vỗ vào cửa sổ .
- **Transformer Beam4** *(sBLEU: 3.38, -0.79)*: Đi xuống một con đường ở Ghana với các đối tác của Fashves , một người được bán trên một chiếc xe bị đột nhiên chạy lên trên cửa sổ .

### Mẫu 16 — Dài (>30 từ) — Mất thông tin / sai nghĩa (Dòng gốc #151, 45 từ)
- **Nguồn (EN):** Due to weathering , due to U.V. light , due to oxidation , this binder , this bitumen , the glue between the aggregates is going to shrink , and if it shrinks , it gets micro-cracks , and it delaminates from the aggregates .
- **Tham chiếu (Ref):** Dưới tác động của thời tiết , bức xạ mặt trời , tình trạng oxy hoá chất nhựa này , nhựa bitum này chất keo dính giữa các khối kết tập này sẽ co lại , và nếu co lại , nó sẽ có những khe nứt cực nhỏ. rồi tróc ra khỏi các khối kết tập .
- **Seq2seq Greedy** *(sBLEU: 4.19)*: Due để kết thúc , do đó , Đức đến Đức . Lời kêu gọi khí oxy , cái này , và những người này có thể đóng băng , và nếu có vết nứt , nó có thể nén nó , nó có thể nén nó lên từ sự phát triển .
- **Seq2seq Beam4** *(sBLEU: 5.34)*: Due để kết thúc , bởi vì Liên hợp Văn Văn , do khí oxy này , và chất thải này , cái tủ lạnh , sự gắn bó giữa sự hung hăng , và nếu có vết nứt , nó sẽ bị nhiễm trùng , và nó có vẻ hấp dẫn .
- **Transformer Greedy** *(sBLEU: 4.37)*: Nhờ đến nhiệt độ , do Vô Vô Vô Cùng , do khí oxi , người cay đắng , đồng hồ giữa các đồng nghiệp sẽ nhét , nếu nó nhét , nó sẽ bị vỡ , và nó sẽ bị vỡ ra khỏi những sự khép kín , và nó đã trì hoãn từ những đồng tính .
- **Transformer Beam4** *(sBLEU: 4.95, +0.58)*: Due để nhấn mạnh , vì ánh sáng , vì khí oxi , binder này , đồng hồ này , chất keo này , keo keo giữa các đồng đội sẽ nhét lên và nếu nó nhét , nó sẽ bị vỡ , và nó sẽ trì hoãn từ các đồng tính .

### Mẫu 17 — Từ hiếm / Subword BPE — Thử thách ngữ nghĩa (Dòng gốc #339, 14 từ)
- **Nguồn (EN):** My father was listening to BBC News on his small , gray radio .
- **Tham chiếu (Ref):** Bố tôi lúc ấy đang nghe tin tức BBC trên chiếc radio màu xám nhỏ của ông ấy
- **Seq2seq Greedy** *(sBLEU: 5.22)*: Bố tôi là nghe BBC News trên radio , radio .
- **Seq2seq Beam4** *(sBLEU: 5.22)*: Bố tôi đã nghe BBC News trên radio , radio .
- **Transformer Greedy** *(sBLEU: 9.90)*: Cha tôi nghe BC News trên đài phát thanh nhỏ của ông , xám .
- **Transformer Beam4** *(sBLEU: 3.14, -6.75)*: Cha tôi đã lắng nghe BBC News trên đài phát thanh nhỏ .

### Mẫu 18 — Từ hiếm / Subword BPE — Thử thách ngữ nghĩa (Dòng gốc #32, 14 từ)
- **Nguồn (EN):** I was so scared , I thought my heart was going to explode .
- **Tham chiếu (Ref):** Tôi đã vô cùng sợ hãi , và có cảm giác như tim mình sắp nổ tung .
- **Seq2seq Greedy** *(sBLEU: 14.95)*: Tôi rất sợ hãi , tôi nghĩ rằng trái tim của mình sẽ nổ tung .
- **Seq2seq Beam4** *(sBLEU: 15.80)*: Tôi đã rất sợ hãi , tôi nghĩ rằng trái tim của tôi sẽ nổ tung .
- **Transformer Greedy** *(sBLEU: 9.45)*: Tôi sợ hãi , tôi nghĩ trái tim của tôi sẽ khám phá .
- **Transformer Beam4** *(sBLEU: 3.19, -6.26)*: Tôi rất sợ , tôi nghĩ trái tim của tôi sẽ khám phá .

### Mẫu 19 — Từ hiếm / Subword BPE — Beam4 cải thiện (Dòng gốc #892, 13 từ)
- **Nguồn (EN):** It &apos;s one of the six lions which were killed in Nairobi .
- **Tham chiếu (Ref):** Đây là một trong sáu con sư tử đã bị giết ở Nairobi .
- **Seq2seq Greedy** *(sBLEU: 22.36)*: Đó là một trong số 6 con sư tử bị giết chết Nairobi .
- **Seq2seq Beam4** *(sBLEU: 43.75)*: Đó là một trong những 6 con sư tử bị giết ở Nairobi .
- **Transformer Greedy** *(sBLEU: 15.61)*: Đó là một trong 6 sư tử vong do Nairobi .
- **Transformer Beam4** *(sBLEU: 62.07, +46.46)*: Đó là một trong 6 sư tử đã bị giết ở Nairobi .

### Mẫu 20 — Từ hiếm / Subword BPE — Beam4 cải thiện (Dòng gốc #19, 14 từ)
- **Nguồn (EN):** This is a satellite picture showing North Korea at night compared to neighbors .
- **Tham chiếu (Ref):** Đây là một bức ảnh từ vệ tinh chụp Bắc Triều Tiên vào ban đêm trong tương quan với các nước xung quanh .
- **Seq2seq Greedy** *(sBLEU: 7.52)*: Đây là bức ảnh vệ tinh cho thấy Bắc Triều Tối vào đêm đã so với các nhà hàng xóm .
- **Seq2seq Beam4** *(sBLEU: 11.78)*: Đây là bức ảnh vệ tinh cho thấy Bắc Triều Tử vào ban đêm so với các nhà hàng xóm .
- **Transformer Greedy** *(sBLEU: 10.51)*: Đây là bức ảnh vệ tinh cho thấy Bắc Triều Tiên ở trong đêm so với hàng xóm .
- **Transformer Beam4** *(sBLEU: 37.74, +27.23)*: Đây là một bức ảnh vệ tinh cho thấy Bắc Triều Tiên vào ban đêm so với hàng xóm .

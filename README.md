# weakeq-lab — Weak ε-equilibria for time-inconsistent control, exact rational census

Mô hình đồ chơi tự định nghĩa tường minh, lấy cảm hứng từ abstract của
*Weak ε̃-Equilibria for Time-Inconsistent Control in Continuous-Time*
(Jincheng Dong, Zhenhua Wang, Zhou Zhou; arXiv:2612.36342, nộp
22/12/2026). **Chỉ đọc abstract** — lab này không tái lập định nghĩa
weak ε̃-equilibrium, chứng minh hay số liệu liên tục của tác giả; mọi
định nghĩa dưới đây là của lab, và chỗ nào kết quả khác khẳng định
trong abstract thì khác biệt nằm ở định nghĩa, không phải bác bỏ bài
báo.

## Mô hình

MDP chân trời hữu hạn `T` bước, `S` trạng thái, `A` hành động, phần
thưởng và xác suất chuyển đổi là `Fraction` exact. Hàm chiết khấu
`D(k)` theo độ trễ `k`, `D(0)=1`. "Cái tôi" ở thời điểm `t` đánh giá
một chính sách bằng `Σ_k D(k)·E[phần thưởng tại t+k]`. Khi `D` không
phải hàm mũ, các cái tôi bất đồng về đánh đổi giữa hai thời điểm
tương lai — đó là bất nhất theo thời gian (time inconsistency), đo
exact bằng nêm `D(t+k)/D(t) > D(k)` của chiết khấu hyperbolic.

- **Deviation gap** của một chính sách: lợi ích lớn nhất một cái tôi
  đơn lẻ thu được khi đổi hành động tại một `(t, s)` trong khi mọi cái
  tôi sau vẫn theo chính sách. Gap `≤ 0` là cân bằng exact, gap `≤ ε`
  là weak ε-equilibrium theo nghĩa lab. Hai biến thể: gap trên mọi
  `(t, s)` và gap chỉ trên trạng thái tới được từ điểm bắt đầu.
- **Bốn họ chiết khấu exact**: mũ (nhất quán), hyperbolic
  `1/(1+ρk)`, quasi-hyperbolic β–δ, pseudo-exponential (hỗn hợp hai
  hàm mũ).
- **Ba chính sách chuẩn**: cam kết trước (precommitment, cái tôi 0
  khóa mọi cái tôi sau, giải bằng DP), naive (mỗi cái tôi lập kế
  hoạch như thể tương lai sẽ nghe lời, rồi cái tôi sau lập lại từ
  đầu), sophisticated (cân bằng bằng quy nạp ngược). Mọi cân bằng
  được liệt kê bằng DFS ngược thời gian — điều kiện cân bằng tại
  `(t, s)` chỉ phụ thuộc chính sách tương lai — và đối chiếu với
  census liệt kê toàn bộ chính sách trong test.
- **Mô hình vốn cám dỗ**: trạng thái vốn `h ∈ {0,1,2}`, buông thả ăn
  ngay `2+h` và vốn giảm, đầu tư ăn 0 và vốn tăng, bước cuối tiền mặt
  hoá `6h`.
- **Mô hình tiết kiệm lưới mesh**: chân trời 1 chia `N` bước `h=1/N`,
  của cải trên lưới, tiêu thụ `c` mỗi bước, payoff dòng `h·u(c/h)`
  với `u` tuyến tính hoặc bậc hai lõm mạnh, chiết khấu hyperbolic
  liên tục `1/(1+ρkh)`. Cân bằng lưới thô được nhúng vào lưới mịn gấp
  đôi bằng cách chia đôi lượng tiêu thụ mỗi khoảng, rồi đo deviation
  gap trên lưới mịn — bản analogue tự định nghĩa của câu hỏi
  ε = O(h) hay O(h²) trong abstract.

Thư viện chuẩn thuần, mọi số liệu `Fraction` exact (số thập phân trong
README là làm tròn để đọc).

## Phát hiện chính (benchmark 8 bảng, ~37 giây)

- **Bất nhất là sự kiện hiếm trong MDP ngẫu nhiên, không phải mặc
  định**: census 120 MDP ngẫu nhiên (T=4, S=2, A=2) cho mỗi họ chiết
  khấu — chiết khấu mũ loss đúng 0 ở 120/120 (kế hoạch cam kết tự nó
  là cân bằng, naive = sophisticated = cam kết); hyperbolic ρ=1/2
  loss>0 ở **0/120** dù kế hoạch cam kết có gap>0 ở 1/120 (ca duy
  nhất đó gap chỉ ở trạng thái không tới được, gap trên đường đi
  0/120); ρ=2 loss>0 **4/120**, quasi-hyperbolic β=1/4 **6/120**,
  pseudo-exponential **1/120**. Nhưng khi loss xảy ra nó không nhỏ:
  tối đa 0,264 (β=1/2) trên thang phần thưởng 0–4 mỗi bước.
- **Chân trời dài mới làm bất nhất cắn thật**: quasi-hyperbolic
  β=1/3, loss>0 tăng theo T: **2/100 (T=3) → 4 → 7 → 17/100 (T=6)**
  → 16/100 (T=8); số cân bằng trung bình mỗi instance cũng tăng
  2,03 → 3,00.
- **Cân bằng là kim trong đống chính sách, và ε phải to cỡ phần
  thưởng mới nới được**: liệt kê toàn bộ 15.360 chính sách của 60
  MDP (hyperbolic ρ=1), chỉ **0,70%** là cân bằng exact; weak
  ε-equilibrium chiếm 0,82% ở ε=0,1, 1,65% ở ε=0,5, 5,83% ở ε=1 và
  mới 23,95% ở ε=2 — gap trung vị của một chính sách ngẫu nhiên là
  đúng **3,0**, p90 4,25. Một thuật toán xấp xỉ báo "ε-equilibrium"
  với ε nhỏ hơn thang phần thưởng một bậc là đang nói về một tập gần
  như không nới rộng được.
- **Naive gần như luôn là cân bằng trong MDP ngẫu nhiên — nhưng không
  trong mô hình tiết kiệm**: naive không phải cân bằng chỉ ở 4/150
  (T=6,S=3), 1/150 (T=8,S=2), 2/150 (T=5,S=2,A=3) ca quasi-hyperbolic
  β=1/3, và welfare naive khác sophisticated còn ít hơn. Ngược lại ở
  mô hình tiết kiệm bậc hai (γ=1/2, ρ=3, N=8) naive **thắng**
  sophisticated (0,4013 so 0,4010, cam kết 0,4038) vì cái tôi ngây thơ
  tiêu chậm hơn lúc đầu (rate 1,500 so 1,750); đổi γ=1/4 thì naive
  thua (0,5323 so 0,5337) và tiêu nhanh hơn (2,750 so 2,500). "Biết
  mình bất nhất" không tự nó là lợi thế — dấu của hiệu ứng phụ thuộc
  độ cong payoff.
- **Ngưỡng ρ trong mô hình vốn**: cân bằng duy nhất ở mọi ρ quét;
  ρ ≤ 1/2 welfare cân bằng bằng cam kết, ρ=1 kế hoạch cam kết đã mời
  lệch có lãi ở trạng thái ngoài đường đi (gap 0,667, gap tới được
  −0,333) nhưng welfare chưa mất, ρ=2 mất thật (5,067 so 5,444, gap
  tới được 0,600), ρ=4 mất 0,447 (3,894 so 4,341). Gap mọi trạng thái
  luôn phình hơn gap tới được (2,600 so 1,222 tại ρ=4) — báo cáo gap
  mà không nói tập trạng thái là báo cáo thiếu.
- **Khóa cam kết phải khóa đúng bước, khóa sai bước có thể làm hại**:
  tại ρ=2 khóa duy nhất bước t=2 khôi phục **toàn bộ** welfare cam
  kết (5,444), khóa t=1, t=3, t=4 hay t≥3 không khôi phục được gì
  (5,067). Tại ρ=4 khóa riêng t=2 còn **tệ hơn không khóa**
  (3,748 < 3,894), khóa t=3 khôi phục một phần (4,152), chỉ khóa
  t≥2 mới trọn (4,341). Cam kết một phần không đơn điệu theo số bước
  khóa.
- **Chọn cân bằng hiếm khi quan trọng**: 150 MDP (T=5,S=2,A=3,
  hyperbolic ρ=1) có trung bình 3,88 cân bằng/instance, tối đa 96,
  nhưng chỉ **2/150** instance có cân bằng khác welfare (spread tối
  đa 0,060) và tie-break quy nạp ngược chỉ đổi welfare ở 2/150.
  Đa cân bằng chủ yếu là đa dạng ngoài đường đi.
- **Nhúng lưới mesh: bậc một cho bậc hai, hằng số cho tuyến tính —
  theo định nghĩa nhúng của lab**: gap nhúng payoff bậc hai
  (γ=1/2) giảm **đúng một nửa** mỗi lần lưới mịn gấp đôi
  (0,105469 → 0,052734 → 0,026367 → 0,013184, N=2→16), tức Θ(h)
  chứ không Θ(h²); payoff tuyến tính gap mọi trạng thái **hằng đúng
  0,5** mọi N (tiêu thụ bang-bang bị chia đôi khi nhúng, cái tôi mịn
  lệch ăn hết ngay), trong khi gap trên đường tới được giảm
  0,181 → 0,111 → 0,064 → 0,035 (tỉ lệ tiến về 2, Θ(h)). Argmax luôn
  ở bước mịn cuối cùng: gap bị chi phối bởi biên chân trời, nơi tốc
  độ tiêu thụ trung bình của khoảng thô cuối không phải tốc độ tức
  thời cuối — lõm mạnh không cứu được biên. Abstract khẳng định
  ε̃=O(δ²) khi payoff lõm mạnh với định nghĩa weak ε̃-equilibrium và
  cách nhúng generator của tác giả; lab cho thấy kết luận bậc hai
  **không** sống sót qua cách nhúng chia-đôi ngây thơ và gap max-trên-
  mọi-trạng-thái, nên bậc của ε là tính chất của định nghĩa, không
  chỉ của payoff.

## Lỗi lab đã bắt

Bản đầu của bảng giá trị dịch `G[j][t][s]` cắt cụt chỉ số dịch
`j ≤ T−t`, làm welfare cân bằng **vượt** welfare cam kết (5,933 >
4,600 ở mô hình vốn ρ=1/4) — bất khả thi vì cam kết là tối ưu của cái
tôi 0 trên mọi chính sách. Sửa cho `j` chạy đủ `0..T` ở mọi `t` (cùng
lỗi ở mô hình tiết kiệm), thêm test oracle đệ quy độc lập đối chiếu
`G[0]` và deviation gain từng ô. Bài học: bất đẳng thức welfare
cam kết ≥ mọi chính sách là test rẻ nhất bắt lỗi đánh giá.

## Chạy

```bash
python3 -m unittest discover -s tests   # 21 test, ~8 giây
python3 -m benchmarks.bench             # 8 bảng, ~37 giây
```

## English summary

Exact-rational toy lab for time-inconsistent control, inspired by the
abstract of arXiv:2612.36342 (abstract only; the authors' continuous-
time weak ε̃-equilibrium is not reproduced). Finite-horizon MDPs with
`Fraction` rewards/transitions, four discount families (exponential,
hyperbolic, quasi-hyperbolic, pseudo-exponential), deviation gap as
the lab's weak-ε criterion, exhaustive equilibrium census via
backward DFS cross-checked against full policy enumeration,
precommitment/naive/sophisticated policies, a temptation-capital
model, commitment locks, and a mesh-refinement saving model.
Findings: welfare loss from time inconsistency is rare in random MDPs
(0–6/120 instances at T=4 depending on family) but grows with horizon
(2/100 at T=3 to 17/100 at T=6); only 0.70% of all policies are exact
equilibria and the weak-ε share stays under 2% until ε reaches the
reward scale (median policy gap 3.0); the naive policy is almost
always an equilibrium in random MDPs yet can beat or lose to the
sophisticated one in the saving model depending on payoff curvature;
locking a single pivotal step can recover the full commitment value
while locking the wrong step can hurt; under the lab's split-half
mesh embedding the deviation gap is Θ(h) for quadratic payoff and
constant 0.5 for linear payoff (boundary-dominated), so the O(h²)
rate is a property of the embedding/definition, not of concavity
alone.

## Nguồn

- Jincheng Dong, Zhenhua Wang, Zhou Zhou, *Weak ε̃-Equilibria for
  Time-Inconsistent Control in Continuous-Time*, arXiv:2612.36342
  (nộp 22/12/2026), https://arxiv.org/abs/2612.36342 — chỉ đọc
  abstract.

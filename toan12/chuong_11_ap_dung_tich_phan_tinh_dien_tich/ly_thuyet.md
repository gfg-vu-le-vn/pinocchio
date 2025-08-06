# Áp dụng tích phân tính diện tích và thể tích - Lý thuyết và ví dụ

## Ứng dụng của tích phân trong hình học

### I. Tính diện tích hình phẳng

#### 1. Hình phẳng giới hạn bởi 1 đường cong và trục hoành

Giả sử hàm số $ y = f(x) $ liên tục trên đoạn $[a, b]$ và $ f(x) > 0, \, \forall x \in [a, b] $. Khi đó, diện tích hình phẳng giới hạn bởi 4 đường: $ y = f(x) $, trục hoành, các đường thẳng $ x = a, \, x = b $ là:
$
S = \int_a^b f(x) \, dx
$

- Nếu $ f(x) \leq 0, \, \forall x \in [a, b] $, thì $-f(x) > 0, \, \forall x \in [a, b] $. Khi đó:
$
S = \int_a^b (-f(x)) \, dx.
$

Tóm lại: Diện tích hình phẳng giới hạn bởi các đường: $ y = f(x) $, trục hoành, $ x = a $, $ x = b $ là:
$
S = \int_a^b |f(x)| \, dx
$

Nếu chia nhỏ đoạn $[a,b]$ tại các điểm $b,c,d$:
$
S = S_1 + S_2 + S_3 = \int_a^b f(x) \, dx - \int_b^c f(x) \, dx + \int_c^d f(x) \, dx
$

- Nếu đồ thị hàm $ f(x) $ không cắt trục hoành trong đoạn $[a, b]$ (nghĩa là $ f(x) = 0 $ không có nghiệm trong $[a, b]$), thì:
$
\int_a^b |f(x)| \, dx = \left| \int_a^b f(x) \, dx \right|
$

- Nếu đồ thị hàm $ f(x) $ cắt đoạn $[a, b]$ tại $ x_1, x_2 $ thì:
$
\int_a^b |f(x)| \, dx = \int_a^{x_1} |f(x)| \, dx + \int_{x_1}^{x_2} |f(x)| \, dx + \int_{x_2}^b |f(x)| \, dx
$

$
= \left| \int_a^{x_1} f(x) \, dx \right| + \left| \int_{x_1}^{x_2} f(x) \, dx \right| + \left| \int_{x_2}^b f(x) \, dx \right|
$

---

#### 2. Diện tích hình phẳng giới hạn bởi 2 đường cong

Diện tích hình phẳng giới hạn bởi 4 đường: $ y = f(x) $, $ y = g(x) $, $ x = a $, $ x = b $ là:
$
S = \int_a^b |f(x) - g(x)| \, dx
$

Nếu xác định được miền nào nằm trên—giả sử $ f(x) \geq g(x) $ trên đoạn:
$
S = \int_a^b (f(x) - g(x)) \, dx
$

Nếu trên đoạn $[a,c]$ đường $ g(x) $ nằm trên, còn $[c,b]$ thì $ f(x) $ nằm trên:
$
S = S_1 + S_2 = \int_a^c (g(x) - f(x)) \, dx + \int_c^b (f(x) - g(x)) \, dx
$

- Nếu $ f(x) - g(x) = 0 $ không có nghiệm trên $[a, b]$, thì:
$
S = \left| \int_a^b (f(x) - g(x)) \, dx \right|
$

- Nếu $ f(x) - g(x) = 0 $ có $ n $ nghiệm $ x_1, x_2, \ldots, x_n $ thuộc $[a, b]$, thì:
$
S = \int_a^{x_1} |f(x) - g(x)| \, dx + \int_{x_1}^{x_2} |f(x) - g(x)| \, dx + \ldots + \int_{x_n}^b |f(x) - g(x)| \, dx
$
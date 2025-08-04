Your task is to convert the ENTIRE article found at the given links to clean Markdown. Using tool to get the html content of the links

Requirements:
1. Keep EVERY heading, paragraph, list, table, example (“Ví dụ”), exercise (“Bài tập”), note, and footer section—do NOT skip or summarise any part.
2. Preserve all Vietnamese accents, punctuation, and line breaks exactly as in the source.
3. Leave every math formula exactly as it appears, wrapped in $ … $ (inline) or $ … $ (display) so it renders correctly in Markdown viewers with MathJax/Katex.
4. Convert HTML tables to Markdown tables where possible; if the source uses images of tables, describe them in plain text.
5. Do NOT include any HTML comments such as <!-- page n --> or “(… tương tự …)”. No ellipses, no “[truncated]”, no omissions.
6. Start the output with the top-level title as “# …” and continue with proper Markdown heading levels (#, ##, ###) mirroring the article’s original hierarchy.
7. Ignore Footer.
8. No added commentary—return only the final Markdown in the code block
9. Do NOT use \( ... \) for inline math; always wrap inline formulas in $ ... $
Example:
```
### Định nghĩa:

Cho hàm số $ y = f(x) $ xác định trên $ [a,b] $.

a) Nếu $ \exists x_0 \in [a,b] $ sao cho $ f(x) \leq f(x_0), \forall x \in [a,b] $, thì $ f(x_0) $ gọi là giá trị lớn nhất của hàm $ f $ trên $ [a,b] $.

Ký hiệu: $ \max\limits_{[a,b]} f(x) = f(x_0) $

b) Nếu $ \exists x_1 \in [a,b] $ sao cho $ f(x) \geq f(x_1), \forall x \in [a,b] $, thì $ f(x_1) $ gọi là giá trị nhỏ nhất của hàm $ f $ trên $ [a,b] $.

Ký hiệu: $ \min\limits_{[a,b]} f(x) = f(x_1) $

### Định lý

Cho hàm số $ y = f(x) $ liên tục trên $ [a,b] $ và có đạo hàm trong $ (a,b) $. Lúc đó:

$
\max\limits_{[a,b]} f(x) = \max \left\{ f(a), f(b), f(x_1), \ldots, f(x_n) \ \middle/ \ x_i \in (a,b), f'(x_i) = 0 \right\}
$

$
\min\limits_{[a,b]} f(x) = \min \left\{ f(a), f(b), f(x_1), \ldots, f(x_n) \ \middle/ \ x_i \in (a,b), f'(x_i) = 0 \right\}
$
```
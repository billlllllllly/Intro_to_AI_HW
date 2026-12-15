# Lecture 7 — Natural Language Processing 期末複習

可以。我已讀過整份 **142 頁 PDF**，也檢查了圖片中的公式與示意圖。下面用繁體中文解釋推理過程，保留關鍵 English terms，並以 **PDF 頁碼**對照原文。後半段的頁腳編號與 PDF 頁碼相差 3 頁。

內容涵蓋整份講義的主題、公式、例子與考前練習。部分頁面只有影片封面或課堂互動，PDF 無法提供影片播放內容與老師口頭補充，我會標示這些限制。以下「考點」是依內容整理的複習重點，實際出題範圍仍由老師決定。來源為這份講義。 （來源檔案：[Lecture 7] Introduction to Natural Language Processing (2).pdf）

---

**一、先理解整堂課的邏輯**

這堂課圍繞一個問題展開。

> 如何把人類語言轉成電腦可以運算的表示，並利用上下文理解意思？

整個發展過程是

```text
文字是離散符號
    ↓
One-hot Encoding 可以辨認字，但缺少語意關係
    ↓
Word Embedding 利用 Context，把字放進向量空間
    ↓
可以支援 Sentiment Analysis 等 NLP tasks
    ↓
如何學到這些向量？
SVD、word2vec、GloVe
    ↓
同一個字可能有不同意思，固定向量受到限制
    ↓
Contextualized Embedding
    ↓
如何處理上下文與順序？
RNN、Bidirectional RNN
    ↓
RNN 的時間相依限制平行運算
    ↓
引出使用 CNN 處理 Sequence 的想法
```

你最後應該能做到五件事。

1. 解釋 One-hot Encoding、Word Embedding、Contextualized Embedding 的差異。
2. 從一段評論抽出完整的 opinion。
3. 建立 Co-occurrence Matrix，解釋 SVD、word2vec、GloVe 的訓練邏輯。
4. 看懂 RNN 的 forward computation、loss 與 BPTT。
5. 比較 Deep RNN、Bidirectional RNN 與 CNN。

---

**二、課程開場與現代 AI 的評估觀念，p.1–24**

**p.1–6 的課程安排**

p.1 是課程封面，p.2–4 是 Old Syllabus，p.5–6 是 New Syllabus。

New Syllabus 將這堂 NLP 放在 Attention、Transformers、Foundation Models 之前。原因可以從內容順序理解，先學會文字表示與 Sequence，再往後理解更進階的架構。

新版後半學期依序安排 NLP、Attention／Transformers／Foundation Models、Modern Computer Vision／Multimodal AI、Generative AI、AI Agents／Reinforcement Learning、Learning without Explicit Labels、Reliable and Responsible AI。表上 Final Exam 日期為 12/22。

**p.7–9，ChatGPT 與 benchmark**

p.7 用 ChatGPT 引入 Language Model 的應用。

p.8 提到 GPT-4 在模擬律師考試約第 90 percentile。要會分辨兩種數字。

- **Percentile** 表示相對於其他考生的位置。
- **Accuracy** 表示答對題數占總題數的比例。

第 90 percentile 表示大約高於 90% 的比較對象，無法直接解讀成答對 90% 題目。

p.9 的投影片列出 GPT-5 的三種評估結果。

| Benchmark | 投影片列出的結果 | 主要測量內容 |
|---|---:|---|
| AIME 2025 | 94.6% | 競賽數學，該表標示無工具 |
| SWE-bench Verified | 74.9% | 修復真實 repository 的程式問題 |
| MMMU | 84.2% | 跨學科的圖文理解 |

比較結果時，要一起看 dataset version、是否使用 tools、reasoning time 與 evaluation procedure。測試條件會影響數字代表的意義。

這些模型名稱、日期與分數在這裡是依講義整理。

**p.10–11，24-point game**

題目要求使用 3、3、8、8，每個數字恰好一次，得到 24。

一個解答是

\[
\frac{8}{3-\frac83}=24
\]

驗證過程是

\[
3-\frac83=\frac13
\]

所以

\[
8\div\frac13=24
\]

同時檢查算式用了兩個 3、兩個 8。

這個例子的重點是，**驗收答案需要同時檢查結果與限制條件**。p.11 是對應的 Slido 互動頁。

**p.12–18，Model、Agent 與工具**

p.12 的模型表，依講義列出的定位區分複雜推理、成本與能力平衡、視覺與電腦操作、大量明確任務。

背後的觀念是，選擇模型需要考慮 task requirements、capability、cost 與 execution environment。

p.13 用成績表分析說明 Agent 的工作流程。

```text
理解任務
→ 讀取檔案
→ 寫程式
→ 執行
→ 查看結果或錯誤
→ 修正
→ 驗證交付成果
```

驗收時要檢查平均值、missing values 的處理方式，以及圖表是否符合原始資料。

p.14–17 以 Pokémon 與遊戲畫面說明長期互動的挑戰。

- **Perception** 要辨認角色、門與障礙物。
- **Memory** 要記住去過哪裡、試過什麼方法。
- **Planning** 要決定接下來的行動。
- **Recovery** 要在卡關後調整策略。

p.16–17 包含遊戲展示畫面，PDF 中只能確認靜態畫面。

p.18 的桌面照片轉賽車遊戲例子，涉及辨識物件、建立場景、產生材質、寫程式、檢查 collision。要驗證遊戲是否真的能執行、控制是否有效，以及碰撞行為是否合理。

**p.19，Quantization 與模型記憶體**

投影片用 27B parameters、每個 parameter 4 bits 示範權重容量。

\[
27\times10^9\times4\div8
=13.5\times10^9\text{ bytes}
\]

也就是約 13.5 GB，這裡使用十進位 GB。

一般計算式是

\[
\text{Weight memory}
=
\frac{\text{Number of parameters}\times\text{Bits per parameter}}{8}
\]

實際執行還需要額外記憶體，例如 activations、KV cache 與 runtime overhead。

**Quantization** 透過較低精度表示權重，減少記憶體需求，但速度與品質要透過實驗確認。

另外，**Open weights** 表示可以取得模型權重。完整 training data、training code 與 training procedure 是否公開，需要另外確認。

**p.20，Total parameters 與 Active parameters**

講義以 sparse model 說明兩個概念。

- **Total parameters** 是模型總共儲存的參數。
- **Active parameters** 是處理某次輸入或輸出時實際參與計算的參數。

投影片列出的例子為 552B total parameters，以及 8B／16B input／output active parameters。

Sparse computation 可以降低每次計算所需的運算量，但模型儲存、載入與部署仍受總參數量影響。

**p.21–22，互動世界與不同元件**

World Model 的關鍵是 action 會影響後續世界狀態。

例如轉身再回來，杯子是否仍在原處，需要模型維持長期一致性。

| 元件 | 工作 | 驗收方向 |
|---|---|---|
| Language／Multimodal Model | 理解需求、產生程式、選擇 action | 是否遵守指令 |
| Tools／Execution Environment | 執行程式、render、讀寫資料 | 程式與檔案是否正確 |
| Video Generation Model | 產生視聽 sequence | 品質與時間連續性 |
| Interactive World Model | 根據 action 產生後續世界 | State、causality、長期一致性 |

**p.23，長任務的成功率**

假設每一步獨立，每一步成功率都是 0.99，任何一步失敗都會導致整體失敗。

\[
P(\text{all succeed})=0.99^{50}\approx0.605
\]

因此 50 步全部成功的機率約 60.5%。

這個計算依賴 independence 與「一步失敗就整體失敗」的假設。實際 Agent 可以透過 verification、retry、error recovery 改善任務完成率。

**p.24，Evidence 與驗收**

要檢查三件事。

1. 引用的 title、author、source 是否真的存在。
2. 外部網頁中的文字是待分析資料，還是有權限的指令。這涉及 **Prompt Injection**。
3. 完成的證據是否包含檔案、測試與計算結果。

---

**三、NLP Research Community，p.25–38**

這一段提供研究資源與做 NLP 專案的方法。

**p.25–30，Papers、Conferences 與研究方向**

**ACL Anthology** 收錄大量 NLP papers，可以用來搜尋主題、找近期研究、追蹤 citation，也能當成 dataset，分析 paper、author、institution 之間的關係。

講義列出的主要 conferences 包含 ACL、EMNLP、NAACL，也包含 EACL、IJCNLP、COLING 與 specialized workshops。

p.26 介紹常見的 conference paper 與 double-blind review 流程，並用 2021–2023 的投稿與錄取表呈現研究規模。

讀表時要注意 denominator 與統計口徑。該頁 2023 的 1,074／4,559 約為 23.6%，與同列的 20.7% 並不直接相符，複習時應保留這個疑點。

**ACL Rolling Review，ARR** 的流程可以理解成

```text
Submission
→ Review
→ Author Response
→ Meta-review
→ 修訂後再次送審，或 commit 到 conference
```

p.27 顯示多個 review cycles。p.28 說明作者取得 reviews 後，可以 revise and resubmit，或將 paper 與 reviews commit 到參與的 venue。

**取得 review 與 conference acceptance 是兩個階段。**

p.29 顯示不同 tracks 的投稿與錄取情況，涵蓋 Dialogue、Information Extraction、Information Retrieval、LLM、Machine Learning、Machine Translation、Question Answering、Sentiment Analysis、Summarization、Syntax 等領域。

p.30 說明 NLP 的研究機構涵蓋 universities、企業研究單位與 startups，也存在 medical transcription、legal search、online reviews、news summarization 等應用市場。

**p.31–32，Software 與選工具的方法**

一個 NLP pipeline 可能包含

```text
Cleanup → Tokenization → Morphology → Tagging → Parsing
```

各步驟的功能是

| 步驟 | 功能 |
|---|---|
| Cleanup | 清理文字 |
| Tokenization | 切分 tokens |
| Morphology | 分析詞形、字根與變化 |
| Tagging | 加上 POS 等標籤 |
| Parsing | 分析語法結構 |

講義列出 **NLTK** 與 **GATE**。

選工具要看輸出是否符合需求、評估指標是否合適、在自己的 domain 是否 robust、執行與訓練速度、使用介面、格式、能否重新訓練到新語言，以及是否容易擴充。

這裡最值得記住的是 **Domain shift**。在某個 dataset 上表現好的工具，換到你的資料後可能需要重新評估。

**p.33–34，Datasets 與 Annotation**

NLP datasets 可以包含

- Raw text 或 speech corpora。
- 大型 corpus 的 n-gram counts。
- Metadata，例如 date、author。
- 人工或自動 annotation。
- Parallel text／translation。
- 詞與詞之間的 morphology、semantics、translation 關係。
- Grammar、linguistic features 與 statistical model parameters。

要留意 licensing 與 copyright restrictions。

資料來源包括 papers、Linguistic Data Consortium、competitions、CORPORA mailing list、LREC，以及 crowdsourcing。

Annotation 可以有三個目的。

| 類型 | 意思 |
|---|---|
| Old task, new domain | 相同任務改到新 domain，例如醫療文字的 Parsing |
| New task | 定義新的標註目標 |
| Auxiliary task | 標註輔助資訊，幫助主要任務 |

投影片的 Auxiliary task 例子是標註 subjunctive mood，協助 translation。

**p.35，Data formats**

| Format／概念 | 用途 |
|---|---|
| Unicode | 多語言字元表示 |
| PCM、WAV、AIFF | 未壓縮音訊 |
| BWF、AUP | 音訊與相關 metadata／project 資訊 |
| XML | 文件與結構化 annotation |
| TEI | 忠實表示印刷文本的編碼規範 |
| JSON、Protocol Buffers | Structured data |
| UIMA | Unstructured information 的處理架構 |
| Standoff markup | 原文與 annotations 分開存放 |

**Standoff markup** 例如在 annotation file 記錄「原文某個 offset 區間是一個 Noun Phrase」。

優點是不同團隊可以獨立加入標註。實務上要確認 offset 使用 bytes、characters 或其他單位，也要維持原文版本一致。

**p.36–38**

p.36 列出 surveys、textbooks、tutorial papers 與 conference tutorial slides 等學習資源。p.37 是研究興趣的 Slido 問題，p.38 是正式進入 NLP 表示方法的過場。

---

**四、Word Representation，p.39–52**

**p.39–40，從文字到向量**

模型需要先把文字轉成可以運算的數值。

```text
Text → Tokens → Token IDs → Embedding vectors
```

p.40 是 Tokenizer demonstration。

**Token** 可能是一個完整 word、subword、字元或標點。中文也可能被切成不同大小的單位。因此 token 數量會受到 tokenizer 與輸入文字影響。

**p.41，Distributional Hypothesis**

投影片的核心句是

> “A word is known by the company it keeps.”

意思是，我們可以從一個 word 經常出現的 contexts，推測它的語意。

例如 apple、orange 常出現在 eat、fruit、juice 附近。即使沒有人工告訴模型「它們是水果」，模型也可能從相似的使用方式學到相關性。

要注意，相關詞也可能包含 antonyms。例如 hot、cold 都能出現在「the weather is ___」中。

**p.42，One-hot Encoding 與 Word Embedding**

假設 vocabulary size 是 \(V\)，One-hot vector 的維度就是 \(V\)。

例如

\[
\text{cat}=[1,0,0],\quad
\text{dog}=[0,1,0],\quad
\text{car}=[0,0,1]
\]

不同 words 的 dot product 都是 0，距離也相同，所以這個表示本身沒有表達 cat 與 dog 比較相關。

**Word Embedding** 則把 word 映射到較低維的 dense vector。

\[
\text{cat}=[0.3,-0.2,0.8,\ldots]
\]

其維度 \(d\) 通常遠小於 \(V\)。講義提到 300 維，是常見設定的例子。

| 性質 | One-hot Encoding | Word Embedding |
|---|---|---|
| 維度 | \(V\) | \(d\) |
| 數值 | 大多為 0 | Dense real values |
| 語意關係 | 表示本身沒有學到 | 可以從 corpus 學到 |
| 來源 | 指定索引位置 | 訓練參數 |

投影片把 Bag-of-Words 與 One-hot 放在一起介紹。精確來說，One-hot 常用來表示單一 token，Bag-of-Words 常用來表示整段文字中的 word counts 或 presence。

**p.43–45，Embedding 為什麼重要？**

大量 raw text 可以提供訓練訊號，減少每個任務對 hand-labeled data 的依賴。

同一套 vectors 可以供多個 downstream tasks 使用，這就是 representation learning 的價值。

p.44 用 analogy 示範向量空間的關係。

\[
v_{\text{queen}}
\approx
v_{\text{king}}-v_{\text{man}}+v_{\text{woman}}
\]

圖中也包含 verb tense 與 country–capital。

這表示某些語意關係可能對應到相近的 vector offsets。它是訓練後可能出現的結構，效果會受到 corpus、模型與評估方式影響。

**p.46–51，七種應用**

| Task | Embedding 的用途 | 講義列出的傳統方法 |
|---|---|---|
| Word Similarity | 比較 words 的相似程度 | Edit Distance、WordNet、Porter’s Stemmer、Lemmatization |
| Machine Translation | 支援跨語言的表示與對應 | Rule-based MT、Morphological Transformation |
| POS／NER | 提供詞性與實體辨識 features | MEMM、CRF、Logistic Regression |
| Relation Extraction | 協助找 entities 的關係 | OpenIE、Linear Programming、Bootstrapping |
| Sentiment Analysis | 分類評論、建立 sentiment lexicon | Naive Bayes、Random Forest、SVM |
| Clustering | 直接用 vectors 分群 | K-Means、Agglomerative Clustering |
| Document Semantic Analysis | 表示文件主題與語意分布 | Topic／word distribution 等方法 |

兩個名詞要分清楚。

- **Stemming** 通常用規則移除或修改詞綴。
- **Lemmatization** 透過詞彙與語法資訊還原 lemma，例如 thought → think。

p.46 把 thought → think 放在 Stemming 附近，這個例子更符合 Lemmatization。

常見的向量相似度為

\[
\operatorname{cosine}(u,v)
=
\frac{u^\top v}{\|u\|\|v\|}
\]

它比較方向，較能減少 vector length 對比較的影響。

p.50 提到可以透過 cosine distance 比較新評論與已知評論。實作時還需要先把評論轉成 sentence／document vector，例如對 word vectors 做 aggregation。

**p.52 的三種建構方法**

1. Co-occurrence Matrix + SVD。
2. word2vec。
3. GloVe。

---

**五、Sentiment Analysis，p.53–73**

**p.53–62，任務與應用**

**Sentiment Analysis，SA**，也稱 **Opinion Mining**，研究文字中的 opinion、sentiment、appraisal、evaluation 與 emotion。

p.54 用電影評論說明

- “unbelievably disappointing” 明確偏負面。
- “greatest screwball comedy ever filmed” 明確偏正面。
- “It was a philosophic story…” 需要從完整語意判斷，單看 positive／negative keywords 不容易決定。

p.55–56 是購物網站的 review aggregation。p.57–58 展示 Twitter sentiment 與 consumer confidence、stock market 的研究圖。p.59 是針對特定 target 的 Twitter sentiment application，引用 Distant Supervision 的研究。

補充理解，**Distant Supervision** 利用間接線索產生 labels，例如以 emoticons 提供可能的情緒標籤。這種標籤可能有 noise。

p.60 的應用動機包括人們會參考他人意見、social media 產生大量 opinion data，以及 chatbot 需要理解 emotion。

p.61 區分

- **Sentiment** 偏向感受與情緒態度，例如對經濟狀況感到擔心。
- **Opinion** 偏向對特定議題的判斷，例如認為經濟表現不好。

p.62 說明 SA 同時涉及 NLP、data mining、management 與 social sciences。其輸出看似只是簡單的 polarity，背後需要理解許多語言現象。

**p.64，Opinion 的種類**

| 類型 | 例子 | 推理 |
|---|---|---|
| Direct opinion | “The touch screen is really cool.” | 直接評價 touch screen |
| Indirect opinion | “After taking the drug, my pain has gone.” | 從效果推論對 drug 的評價 |
| Comparative opinion | “iPhone is better than Blackberry.” | 比較兩個 entities |

Comparative opinion 描述相對關係。A 比 B 好，仍需要更多資訊才能決定對 A、B 的絕對評價。

**p.65–67，Opinion quintuple**

最初的表示是 quadruple。

\[
(\text{target},\text{sentiment},\text{holder},\text{time})
\]

但 target 可能同時涉及產品與其中一個功能，所以進一步拆成

\[
\boxed{
(\text{entity},\text{aspect},\text{sentiment},\text{holder},\text{time})
}
\]

| 欄位 | 要回答的問題 |
|---|---|
| Entity | 在評論什麼對象？ |
| Aspect | 對象的哪個部分或特性？ |
| Sentiment | 表達什麼 polarity、rating 或 emotion？ |
| Holder | 是誰的意見？ |
| Time | 什麼時候表達？ |

講義例子中，Abc123 在 5-1-2008 評論 iPhone。

\[
(\text{iPhone},\text{GENERAL},+,\text{Abc123},\text{5-1-2008})
\]

\[
(\text{iPhone},\text{touch\_screen},+,\text{Abc123},\text{5-1-2008})
\]

也可以從文章抽出

\[
(\text{iPhone},\text{voice\_quality},+,\text{Abc123},\text{5-1-2008})
\]

當母親覺得手機太貴，holder 要換成母親。

\[
(\text{iPhone},\text{price},-,\text{mother},\text{5-1-2008})
\]

**文章作者與 opinion holder 可能不同。** 同一篇文章也能包含多個 entities、aspects 與 polarities。

**p.68–71，Opinion Summary**

大量 opinions 需要依 entity 與 aspect 統計。

例如 p.69 的 touch screen 有

- Positive 212。
- Negative 6。

如果只以這兩類計算比例

\[
\text{Positive proportion}
=
\frac{212}{212+6}
\approx97.25\%
\]

需要清楚知道分母是否包含 neutral、mixed 或其他類別。

Opinion Summary 應保留 aspect、正負意見數量，以及代表性的 supporting sentences。p.70–71 展示商品比較、pros／cons 與出現次數。

因此只寫「大家普遍喜歡這支手機」，會失去不同 aspects 的差異與數量資訊。

**p.72，SA 是多個子任務的組合**

```text
Entity Extraction
+ Aspect Extraction
+ Sentiment Classification
+ Holder Extraction
+ Time Extraction
+ Synonym Grouping
+ Coreference Resolution
```

例如 voice quality 與 sound quality 可能需要合併。

“I bought an iPhone. It is great.” 中的 it，需要透過 **Coreference Resolution** 連回 iPhone。

p.63、p.73 是這一段的 roadmap。

---

**六、逐一理解 Sentiment Analysis 的難例，p.74–79**

這些例子非常適合準備情境判斷題。

**p.74，Target 與 Scope**

“Trying out Chrome because Firefox keeps crashing.”

Crashing 的 negative sentiment 指向 Firefox，句子沒有提供足夠資訊來判定使用者喜歡 Chrome。

需要辨認 clause structure 與 sentiment 的 scope。

“I changed to Audi because BMW is so expensive.”

Expensive 描述 BMW 的 price。改用 Audi 的行動本身，無法完整決定 Audi 的品質評價。

“I did not buy BMW because of the high price.”

要判斷 negation 影響的是 buy，並理解 price 與購買決策的關係。

“I am so happy that my iPhone is nothing like my old ugly Droid.”

需要同時處理 happy、nothing like、ugly，以及不同的 target。

**p.75，Domain Knowledge**

“For paintX, one coat can cover the wood color.”

“For paintY, we need three coats to cover the wood color.”

這裡沒有直接說 good 或 bad，但在「遮蓋力強、所需塗層少較好」的 domain knowledge 下，paintX 更有優勢。

這稱得上 **Implicit Sentiment** 的例子。

**p.76，Conditional Sentences 與 Questions**

“If I can find a good camera, I will buy it.”

這是在描述需求與假設，還沒有對特定 camera 提出實際使用評價。

“If you are looking for a good phone, buy Nokia.”

雖然有 if，仍表達對 Nokia 的推薦。

“Are there any great perks for employees?”

這是詢問，無法單從 great 判定公司福利獲得正面評價。

“Any idea how to fix this lousy Sony camera?”

雖然是問句，lousy 已經表達 negative sentiment。

**句型與 sentiment 之間沒有簡單的一對一對應。**

**p.77，Sarcasm**

“What a great car, it stopped working in the second day.”

Great 的表面 polarity 是 positive，但後半句的故障使整體帶有 sarcastic negative sentiment。

需要把前後文、事件與常識一起考慮。

**p.78，四種額外挑戰**

| 例子 | 挑戰 |
|---|---|
| “My goal is to get a tv with good picture quality.” | Desire／goal，尚未評價一台實際使用的 TV |
| “The top of the picture was brighter than the bottom.” | 描述亮度差異，需背景資訊判斷品質含義 |
| Airbed 一開始 wonderful，後來越來越不喜歡 | Sentiment 隨時間改變 |
| “Google steals ideas from Bing, Bing steals market shares from Google.” | 相同 verb 在不同 semantic roles 與搭配中具有不同含義 |

最後一例的 steals ideas 與 steals market shares，需要理解各自事件的意義。

**p.79，整段評論的解析**

評論包含 Nokia、Motorola、Samsung，以及作者與女友兩個 holders。

| 內容 | 正確歸屬 |
|---|---|
| 作者的新手機 | Nokia |
| 女友的手機 | Motorola |
| 作者以前的手機 | Samsung |
| “voice on my phone was not so clear” | Nokia 的 voice quality，作者負面 |
| “worse than my previous Samsung” | Nokia 的 voice quality 相對 Samsung 較差 |
| “battery life was short” | Nokia 的 battery life，作者負面 |
| “girlfriend was quite happy with her phone” | Motorola，女友正面 |
| “wanted a phone with good sound quality” | 作者的需求 |
| “purchase was a real disappointment” | Nokia，作者整體負面 |
| “returned the phone yesterday” | 退貨事件，需與購買及評論時間區分 |

這個例子把 entity linking、coreference、comparison、aspect、holder、time 與 sentiment 全部結合在一起。

---

**七、Co-occurrence Matrix 與 SVD，p.80–85**

**p.80–82，從 Context 建立 counts**

Corpus 為

```text
I like deep learning.
I like NLP.
I enjoy flying.
```

投影片使用前後相鄰 word 作為 context。

定義

\[
X_{ij}
=
\text{word }j\text{ 出現在 word }i\text{ 的 context 中的次數}
\]

例如

\[
X_{\text{I,like}}=2
\]

因為前兩句都有 I like。

同樣地

\[
X_{\text{I,enjoy}}=1
\]

\[
X_{\text{like,deep}}=1
\]

\[
X_{\text{like,NLP}}=1
\]

投影片也把句點當成一個 token。

在左右相鄰都計數，而且權重相同的設定下，matrix 是 symmetric。若只統計右側 context，就可能得到 asymmetric matrix。

每一列可以當成該 word 的 context profile。若兩個 words 的 profiles 相似，就可能具有相關的用法。

**p.81、83，SVD 降維**

\[
X=U\Sigma V^\top
\]

講義也用 \(D\) 表示中間的 diagonal matrix。

- \(U\) 的 columns 是 left singular vectors。
- \(\Sigma\) 包含 singular values。
- \(V\) 的 columns 是 right singular vectors。

保留最大的 \(d\) 個 singular values，得到

\[
X\approx U_d\Sigma_dV_d^\top
\]

這是 rank-\(d\) approximation。

可以用 \(U_d\)，或 \(U_d\Sigma_d\) 的每一列表示 word，具體採用哪個形式取決於設計。

其邏輯是，把原本需要對每個 context word 記一個數字的高維表示，壓縮成較少的 latent dimensions。

**p.84–85，限制與視覺化**

當 vocabulary size 是 \(V\)，完整 word–word matrix 有 \(V^2\) 個位置。

因此 large vocabulary 會帶來儲存與分解成本。Sparse matrix 可以減輕部分成本，但規模仍是問題。

p.85 是低維投影圖，用來觀察 word relationships。低維圖方便理解，但會丟失原空間的資訊。

---

**八、word2vec，p.86–103**

**p.86–88，從 prediction 學 representation**

word2vec 從 corpus 產生 word–context training examples，透過預測任務學 vectors。

主要有兩個方向。

| 架構 | Input | Prediction |
|---|---|---|
| CBOW | 周圍的 context words | 中心 word |
| Skip-gram | 中心 word | 周圍的 context words |

例如 “I like deep learning”，中心 word 是 deep。

- CBOW 用 like、learning 預測 deep。
- Skip-gram 用 deep 預測 like、learning。

CBOW 的基本設計會對 context vectors 做 sum 或 average，因此不直接保留這些 context words 的排列順序。

**p.88，完整流程圖**

```text
Input Corpus
→ Vocabulary Builder
→ Context Builder
→ CBOW 或 Skip-gram
→ Parameter Learning
```

圖中另外列出

- **Lossy Counting**，以近似方式維護 counts。
- **Dynamic Window Scaling**，調整 context window。
- **Subsampling**，減少高頻 words 的訓練占比。
- **Pruning**，移除部分低價值項目。
- **Backpropagation**。
- **Hierarchical Softmax**。
- **Negative Sampling**。

Hierarchical Softmax 利用 tree structure 分解 word prediction 的機率，以降低大型 vocabulary 的計算成本。

**p.89–90，Training pairs**

若 context 定義為下一個 word，句子

```text
I ate the cat .
```

會產生

```text
(I, ate)
(ate, the)
(the, cat)
(cat, .)
```

p.90 的 training data 包含 eat–apple、eat–orange、eat–rice、drink–juice、drink–milk、drink–water，以及 orange–juice、apple–juice、rice–milk 等配對。

Apple、orange 因為與 eat、juice 有相近關係，可能學到相關 vectors。Rice 同時涉及 eat 與 milk，顯示同一個 word 可以參與多種關係。

**p.91–95，Skip-gram 的數學**

每個 word 有兩套 vectors。

\[
v_w=\text{input／center vector}
\]

\[
u_c=\text{output／context vector}
\]

使用 dot product 當作配對分數。

\[
s(w,c)=u_c^\top v_w
\]

再透過 Softmax 轉成 conditional probability。

\[
\boxed{
P(c\mid w)
=
\frac{\exp(u_c^\top v_w)}
{\sum_{c'\in\mathcal V}\exp(u_{c'}^\top v_w)}
}
\]

分子是實際 context word 的 exponentiated score，分母對 vocabulary 中所有候選 context words 加總。

訓練目標是提高真實配對的機率。

\[
\max_\theta
\prod_{t=1}^{T}
\prod_{c\in C(w_t)}
P(c\mid w_t;\theta)
\]

取 log 後變成

\[
\max_\theta
\sum_{t=1}^{T}
\sum_{c\in C(w_t)}
\log P(c\mid w_t;\theta)
\]

實際常用 negative log-likelihood 作為要最小化的 loss。

\[
\boxed{
L
=
-\sum_t\sum_{c\in C(w_t)}
\log P(c\mid w_t)
}
\]

取 log 可以把連乘改成加總，也能降低大量小機率連乘造成的 numerical underflow。

**Matrix dimensions**

依講義的 row-vector convention

\[
x\in\mathbb R^{1\times V}
\]

\[
W\in\mathbb R^{V\times d}
\]

\[
h=xW\in\mathbb R^{1\times d}
\]

\[
W'\in\mathbb R^{d\times V}
\]

\[
z=hW'\in\mathbb R^{1\times V}
\]

\[
\hat y=\operatorname{softmax}(z)
\]

One-hot input 乘上 \(W\)，等於取出該 word 對應的一列 embedding。

這個 hidden layer 是線性的 embedding lookup。

**p.93–94，中文 training example**

講義用的 token sequence 是

```text
美國／總統／川普／參加／大甲／媽祖／遶境
```

window size = 1。

例如

\[
C(\text{總統})=\{\text{美國},\text{川普}\}
\]

\[
C(\text{川普})=\{\text{總統},\text{參加}\}
\]

\[
C(\text{媽祖})=\{\text{大甲},\text{遶境}\}
\]

有 7 個 tokens、6 個相鄰關係，左右方向都產生配對，所以共有

\[
2(7-1)=12
\]

個 directed training pairs。邊界外的空位不當成實際 word。

**p.95，為什麼有 \(W\) 與 \(W'\)？**

中心 word 與 context word 扮演不同角色，兩套 vectors 可以各自學習這兩種角色。

講義用同一向量的 self dot product 示範

\[
[-3,2,1,-2,4]\cdot[-3,2,1,-2,4]=34
\]

若強制所有角色都使用同一套 vector，word 對自己的 score 就會受到 \(\|v_w\|^2\) 的限制。兩套 vectors 提供更大的建模彈性。

訓練後可以使用 input embeddings、output embeddings，或組合兩者。使用方式需要在實作中指定。

**p.96–100，圖示提出的問題**

這幾頁用點與圈選展示 word relationships，接著引出如何有效率地學習正例與負例。

Full Softmax 的分母要計算所有 vocabulary words。對單一 pair 而言，計算量大致隨 \(Vd\) 成長。

因此 large vocabulary 時，每次更新的成本很高。

**p.101，Negative Sampling**

把真實配對視為 positive sample，另外抽出 \(K\) 個 noise words 作為 negative samples。

對 positive pair \((w,c)\)，最大化

\[
\boxed{
\log\sigma(u_c^\top v_w)
+
\sum_{k=1}^{K}
\log\sigma(-u_{n_k}^\top v_w)
}
\]

其中

\[
\sigma(z)=\frac1{1+e^{-z}}
\]

第一項希望 positive pair 的 score 上升。第二項希望 sampled negative pairs 的 scores 下降。

每次只更新中心 word、真實 context，以及抽到的 negatives，成本約為 \(O((K+1)d)\)。

Negative Sampling 使用 binary discrimination objective，因此這裡的 sigmoid score 與 Full Softmax 的 normalized \(P(c\mid w)\) 要分清楚。

講義以 Trump–NBA、Trump–Vitamin C、Trump–Washing Machine 作為負例直覺。實際訓練的 negatives 來自 sampling distribution，偶爾也可能抽到合理的 context。

補充常見設定，noise distribution 可以使用

\[
P_{\text{noise}}(w)\propto f(w)^{3/4}
\]

這使 sampling 仍參考頻率，同時降低最高頻 words 的支配程度。

**p.102–103，實作與視覺化**

講義列出 Gensim、Google 原始 word2vec C code，以及 WEVI visualization。

實驗時常調整 embedding dimension、window size、negative samples、minimum count、subsampling 與 epochs。這些設定會影響訓練成本與學到的關係。

---

**九、GloVe，p.104–109**

**GloVe = Global Vectors for Word Representation。**

它先統計 corpus 的 co-occurrence，再學出能反映這些統計關係的 vectors。

**p.105，Distance weighting**

除了決定 window 範圍，也可以依距離給權重。

\[
\text{weight}=\frac1d
\]

其中 \(d\) 是 word distance。

相鄰 word 權重為 1，隔兩格權重為 \(1/2\)。這使較近的 words 對 count 的影響更大。

**p.106–107，Probability ratio 的語意**

定義

\[
P_{ik}=P(k\mid i)=\frac{X_{ik}}{X_i}
\]

其中 \(X_i=\sum_kX_{ik}\)。

以 ice 與 steam 為例，觀察

\[
\frac{P(k\mid\text{ice})}{P(k\mid\text{steam})}
\]

講義表中的數值為

| Context \(k\) | Ratio | 意義 |
|---|---:|---|
| solid | 8.9 | 比較偏向 ice |
| gas | 0.085 | 比較偏向 steam |
| water | 1.36 | 兩者都相關 |
| fashion | 0.96 | 兩者都不太相關 |

Water 與 fashion 的 ratios 都接近 1，但原因不同。前者與兩個 words 都相關，後者與兩者都較不相關。

Ratio 能指出哪些 contexts 有助於區分兩個 words。

**p.108，從 ratio 推到 dot product**

希望某個函數滿足

\[
F(w_i-w_j,\tilde w_k)
=
\frac{P_{ik}}{P_{jk}}
\]

Word difference 表達兩個 words 的關係，再與 context vector 做 dot product，得到 scalar。

\[
F((w_i-w_j)^\top\tilde w_k)
=
\frac{P_{ik}}{P_{jk}}
\]

選擇 exponential，可以利用

\[
e^{a-b}=\frac{e^a}{e^b}
\]

因此

\[
(w_i-w_j)^\top\tilde w_k
=
\log P_{ik}-\log P_{jk}
\]

又因為

\[
\log P_{ik}
=
\log X_{ik}-\log X_i
\]

便能引出用 dot product、biases 去擬合 log co-occurrence counts 的設計。

**p.109，GloVe objective**

\[
\boxed{
J=
\sum_{i,j}
f(X_{ij})
\left(
w_i^\top\tilde w_j+b_i+\tilde b_j-\log X_{ij}
\right)^2
}
\]

它是 **Weighted Least Squares**。

| 符號 | 意思 |
|---|---|
| \(X_{ij}\) | Co-occurrence count |
| \(w_i\) | Word vector |
| \(\tilde w_j\) | Context vector |
| \(b_i,\tilde b_j\) | Biases |
| \(f(X_{ij})\) | 這個 pair 的權重 |

目標是讓

\[
w_i^\top\tilde w_j+b_i+\tilde b_j
\approx\log X_{ij}
\]

Weighting function 為

\[
f(x)=
\begin{cases}
(x/x_{\max})^\alpha,&0<x<x_{\max}\\
1,&x\ge x_{\max}
\end{cases}
\]

投影片使用

\[
x_{\max}=100,\qquad\alpha=\frac34
\]

低頻 pairs 的權重較低，頻率增加時權重上升，達門檻後 capped at 1。

由於包含 \(\log X_{ij}\)，實作上對 nonzero co-occurrences 計算 objective。

例如

\[
f(100)=1
\]

\[
f(25)=(25/100)^{3/4}\approx0.354
\]

**三種方法比較**

| 方法 | 訓練核心 | 主要成本／限制 |
|---|---|---|
| SVD | 對 count matrix 做 low-rank approximation | Matrix 與 decomposition 規模 |
| word2vec | 預測 word–context relationships | 大型 output space，需效率技巧 |
| GloVe | 擬合 log co-occurrence counts | 建立與儲存 co-occurrence statistics |

---

**十、從 Fixed Embedding 到 Contextualized Embedding，p.110–117**

**p.110，Embedding 的限制**

投影片列出 vulnerability、訓練時間、結果不一致，以及難以解釋與視覺化。

理解這些限制時，要連回資料與表示方式。

- Corpus 的偏差會影響 vectors。
- Rare words 可用的資訊較少。
- Random initialization 與 hyperparameters 可能改變結果。
- 每個 dimension 通常沒有直接、固定的人類語意。
- 高維關係投影到 2D 後會失真。

**p.111–114，一個 word 可能有多個 senses**

Fixed Embedding 對同一個 vocabulary item 產生一個固定 vector。

但 bank 可以出現在

```text
deposit money in the bank
stand on the river bank
the hospital has a blood bank
```

分別涉及銀行、河岸、血液儲存機構。

只靠 word identity，難以決定當前是哪個 sense。

p.113 也比較了 One-hot、Word Embedding 與 Word Class。Word Class 將 words 放進離散類別，Embedding 則用連續空間表達關係。

**p.115–116，中文歧義**

「小明走了一天了」可能涉及走路，也可能是離開或過世的語意，需 context 判斷。

「單身的原因是誰都看不上」可能表示

- 自己看不上任何人。
- 沒有人看得上自己。

第二個例子也涉及省略、語法角色與語境。

**p.117，Contextualized Embedding**

\[
h_t=f(w_t,\text{context})
\]

相同 token 在不同句子裡，輸出的 representation 可以不同。

| 類型 | 決定 vector 的資訊 |
|---|---|
| Fixed Embedding | Word identity |
| Contextualized Embedding | Word identity + Context |

因此 money 附近的 bank 與 river 附近的 bank，可以得到不同 representations。

接下來的 RNN 提供一種利用 sequence context 的方式。

---

**十一、RNN 的運算與訓練，p.118–131**

**p.118–123，為什麼需要 Memory？**

一般逐筆處理的 feedforward model，若只看到當下輸入，相同輸入會產生相同輸出。

但某些任務的輸出也取決於之前發生的事情。

講義用逐位加法示範。

\[
144+177=321
\]

從個位開始，輸入 sequence 是

\[
x^1=(4,7),\quad x^2=(4,7),\quad x^3=(1,1)
\]

輸出是

\[
1,\quad2,\quad3
\]

逐步計算如下。

| Step | 當前兩位數 | 前一步 carry | 總和 | 輸出 | 新 carry |
|---|---|---:|---:|---:|---:|
| 1 | 4、7 | 0 | 11 | 1 | 1 |
| 2 | 4、7 | 1 | 12 | 2 | 1 |
| 3 | 1、1 | 1 | 3 | 3 | 0 |

前兩步的當下 input 完全相同，但因 memory 不同，output 不同。

圖中的簡化電路利用 carry 與加總，再以總和減去 \(10\times\text{new carry}\) 得到個位輸出。

**p.124，Speech Recognition**

投影片先用簡化的 DNN 模式，將各個 acoustic frames 分別分類。

但相鄰 frames 與語音順序具有關係，所以希望模型可以利用先前 frames 的資訊。

**p.125–129，RNN forward computation**

採用常見 notation

\[
\boxed{
h_t=\phi(W_xx_t+W_hh_{t-1}+b_h)
}
\]

\[
\boxed{
y_t=\operatorname{softmax}(W_oh_t+b_o)
}
\]

講義的 hidden state 使用 \(a^t\)，input matrix 使用 \(W^i\)。

| 符號 | 意思 |
|---|---|
| \(x_t\) | 當前 input |
| \(h_{t-1}\) | 前一步 hidden state |
| \(h_t\) | 更新後的 memory／representation |
| \(W_x\) | Input → hidden |
| \(W_h\) | Previous hidden → current hidden |
| \(W_o\) | Hidden → output |

例如

\[
h_1=\phi(W_xx_1+W_hh_0+b_h)
\]

\[
h_2=\phi(W_xx_2+W_hh_1+b_h)
\]

\[
h_3=\phi(W_xx_3+W_hh_2+b_h)
\]

因此 \(h_3\) 可以包含 \(x_1,x_2,x_3\) 的資訊。

**Unrolling 與 Parameter Sharing**

把 RNN 沿 time 展開，會畫出很多 cells。

這些 cells 共用同一套 \(W_x,W_h,W_o\)。Sequence 變長時，計算步數增加，但這些 matrices 的數量保持固定。

Input order 會影響 hidden states，因為每一步都建立在先前 state 上。

初始 state 常設成 0，也可以有其他初始化設計。不同獨立 sequences 之間，要有明確的 reset 或 state management。

**維度檢查**

若 input dimension 是 \(m\)，hidden dimension 是 \(d\)，output classes 是 \(k\)

\[
W_x\in\mathbb R^{d\times m}
\]

\[
W_h\in\mathbb R^{d\times d}
\]

\[
W_o\in\mathbb R^{k\times d}
\]

包含 biases 的參數總數為

\[
dm+d^2+kd+d+k
\]

這是依公式補充的計算練習。

**p.130，Loss／Cost**

Squared Error 可以寫成

\[
C=\frac12\sum_{t=1}^{T}\|y_t-\hat y_t\|^2
\]

Classification 常使用 Cross-Entropy。

\[
C=-\sum_{t=1}^{T}\sum_{k=1}^{K}
\hat y_{t,k}\log y_{t,k}
\]

若 target 是 one-hot，可簡化成

\[
C=-\sum_t\log y_{t,r_t}
\]

其中 \(r_t\) 是該時間點的正確類別。

投影片在 Cross-Entropy 前也放了 \(1/2\)。這是整體 scaling，不改變 minimizer 的位置，但會縮放 gradients。

**p.131，BPTT**

**Backpropagation Through Time** 把 unrolled network 視為一個計算圖，再使用 chain rule 計算 gradients。

\[
W\leftarrow W-\eta\frac{\partial C}{\partial W}
\]

因為 parameters 在每個 time step 共用，所以同一 parameter 的 gradient 會累積來自多個時間點的貢獻。

理解訓練困難時，可以看 hidden-state gradient 的形式。

\[
\frac{\partial h_t}{\partial h_{t-1}}
=
\operatorname{diag}(\phi'(z_t))W_h
\]

跨越許多時間步時，需要連乘這些 Jacobians，可能造成

- **Vanishing Gradient**，gradient 越傳越小。
- **Exploding Gradient**，gradient 越傳越大。

這解釋了為什麼 vanilla RNN 難以學習 long-range dependencies。Gradient Clipping 可以幫助控制 exploding gradients，LSTM／GRU 則是後續處理長期資訊的重要架構。

---

**十二、RNN 的變化與 CNN，p.132–142**

**p.132，Elman Network 與 Jordan Network**

| 架構 | 回饋的資訊 |
|---|---|
| Elman Network | 前一步 hidden state |
| Jordan Network | 前一步 output |

Elman 的形式為

\[
h_t=\phi(W_xx_t+W_hh_{t-1})
\]

Jordan 可以寫成

\[
h_t=\phi(W_xx_t+W_yy_{t-1})
\]

考試要能從 feedback arrow 指向的位置辨認架構。

**p.133，Deep RNN**

Deep RNN 在每個 time step 疊加多個 recurrent layers。

\[
h_t^{(\ell)}
=
\phi\left(
W_x^{(\ell)}h_t^{(\ell-1)}
+
W_h^{(\ell)}h_{t-1}^{(\ell)}
+
b^{(\ell)}
\right)
\]

要分辨兩個方向。

- 沿 time 移動，是傳遞 sequence information。
- 沿 layers 向上，是建立更高層的 representations。

增加 sequence length 與增加 network depth 是不同的設計選擇。

**p.134，Bidirectional RNN**

Forward RNN 由左至右讀取。

\[
\overrightarrow h_t
=
f(x_t,\overrightarrow h_{t-1})
\]

Backward RNN 由右至左讀取。

\[
\overleftarrow h_t
=
g(x_t,\overleftarrow h_{t+1})
\]

結合兩個方向，例如

\[
h_t=
[\overrightarrow h_t;\overleftarrow h_t]
\]

同一個位置就能利用左右兩側 context。

Bidirectional RNN 適合已取得完整 sequence 的 tagging、classification 等任務。即時生成時，未來 tokens 尚未產生，能使用的 context 會受限制。

**Deep RNN 與 Bidirectional RNN 可以同時使用。** 前者描述 layers，後者描述 reading directions。

**p.135–136，倒裝句問題**

題目問哪一句「不是倒裝句型」。

- A 惟兄嫂是依。
- B 白雪紛紛何所似。
- C 撒鹽空中差可擬。
- D 不患人之不己知。

答案是 **C**。

A 的「惟……是……」帶有賓語提前，B 的疑問賓語「何」提前，D 的否定句代詞賓語「己」提前。C 是一般陳述結構。

放在這裡的教學意義是，語言理解會涉及 word order、syntax 與較遠位置的關係。

**p.137–139，展示頁**

這幾頁只有影片圖示或人物影片畫面。靜態 PDF 沒有提供可確認的完整內容，因此無法還原老師對影片的解說。

**p.140–141，使用 CNN 處理 Sequence**

RNN 有時間上的 dependency。

\[
h_t\text{ 需要 }h_{t-1}
\]

因此同一條 sequence 的 hidden states 難以全部同時完成。

CNN 在同一層的不同位置，可以直接對 local windows 計算，因此更容易 parallelize。

單層 CNN 的 **Receptive Field** 有限，疊加 layers 可以擴大涵蓋範圍。

補充一個計算公式，若 stride = 1、沒有 dilation、每層 kernel size 都是 \(k\)，疊加 \(L\) 層後

\[
R=1+L(k-1)
\]

例如 \(k=3,L=3\)

\[
R=1+3(2)=7
\]

| 架構 | 如何取得 context | 計算特性 |
|---|---|---|
| RNN | 沿 time 傳遞 state | 有 sequential dependency |
| Bidirectional RNN | 前後兩個方向傳遞 state | 可利用左右 context |
| CNN | Local windows，疊層擴大範圍 | 同層位置較易平行運算 |

p.142 是 Questions 結束頁。

---

**十三、考前應該能閉卷寫出的公式**

| 主題 | 公式 |
|---|---|
| Cosine Similarity | \(\frac{u^\top v}{\|u\|\|v\|}\) |
| SVD | \(X=U\Sigma V^\top\) |
| Truncated SVD | \(X\approx U_d\Sigma_dV_d^\top\) |
| Skip-gram probability | \(P(c\mid w)=\frac{e^{u_c^\top v_w}}{\sum_{c'}e^{u_{c'}^\top v_w}}\) |
| Skip-gram loss | \(-\sum_t\sum_{c\in C(w_t)}\log P(c\mid w_t)\) |
| Negative Sampling | \(\log\sigma(u_c^\top v_w)+\sum_k\log\sigma(-u_{n_k}^\top v_w)\) |
| GloVe | \(\sum_{i,j}f(X_{ij})(w_i^\top\tilde w_j+b_i+\tilde b_j-\log X_{ij})^2\) |
| RNN state | \(h_t=\phi(W_xx_t+W_hh_{t-1}+b_h)\) |
| RNN output | \(y_t=\operatorname{softmax}(W_oh_t+b_o)\) |
| Cross-Entropy | \(-\sum_t\log y_{t,r_t}\) |
| Gradient Descent | \(W\leftarrow W-\eta\nabla_W C\) |

寫完每個公式後，要能口頭解釋每個符號，以及「模型希望提高或降低什麼」。

---

**十四、Final Exam 練習，附答案**

先遮住答案自己完成，特別注意計算與理由。

**1. 為什麼 One-hot Encoding 難以直接表示語意相似度？**

不同 words 的 vectors 彼此 orthogonal，dot product 為 0，距離相同，表示本身無法反映語意遠近。

**2. Word Embedding 為什麼可能把 antonyms 放得很近？**

因為 antonyms 可能出現在相似的 contexts。Distributional similarity 會捕捉使用情境的相似性。

**3. Corpus 是 “I like NLP”，window size = 1，Skip-gram 有哪些 pairs？**

\[
(\text{I,like}),\ 
(\text{like,I}),\ 
(\text{like,NLP}),\ 
(\text{NLP,like})
\]

共 4 個。

**4. Vocabulary size = 10,000、embedding dimension = 100，word2vec 的 \(W\) 與 \(W'\) 共有多少參數？**

\[
10{,}000\times100+
100\times10{,}000
=
2{,}000{,}000
\]

這裡未包含額外 biases。

**5. Skip-gram 的 Softmax 為什麼昂貴？**

分母需要對 vocabulary 中的候選 words 計算 scores 並加總。

**6. Negative Sampling 在做什麼？**

提高真實 word–context pair 的 binary classification score，降低 sampled noise pairs 的 score。

**7. GloVe 為什麼使用 co-occurrence probability ratios？**

Ratios 能呈現哪些 context words 有助於區分兩個 target words，例如 solid 區分 ice 與 steam。

**8. GloVe 為什麼需要 weighting function？**

降低低頻 pairs 的影響，並對高頻 pairs 的權重設上限。

**9. 把這句轉成 quintuple。**

“Mary said on Monday that the iPhone battery life was terrible.”

\[
(\text{iPhone},\text{battery life},-,\text{Mary},\text{Monday})
\]

**10. “If I find a good camera, I will buy it.” 是否表達對某台相機的 positive opinion？**

句子描述假設與購買需求，尚未對特定 camera 的實際品質做評價。

**11. 為什麼 Fixed Embedding 無法充分處理 bank？**

同一個 word identity 對應同一個 vector，但不同 sentences 中可能涉及不同 senses。

**12. RNN 的 input 相同時，output 是否一定相同？**

還要看 previous hidden state。加法例子前兩步的 input 都是 \((4,7)\)，carry 不同，使 outputs 分別為 1 與 2。

**13. RNN sequence length 加倍，參數量是否加倍？**

共用同一組 recurrent parameters 時，參數量保持固定。計算量與訓練時需要保存的 activations 通常會增加。

**14. 假設 input dimension = 5、hidden dimension = 10、output classes = 3，RNN 含 biases 有多少 parameters？**

\[
W_x:10\times5=50
\]

\[
W_h:10\times10=100
\]

\[
W_o:3\times10=30
\]

\[
b_h:10,\quad b_o:3
\]

總共

\[
50+100+30+10+3=\boxed{193}
\]

**15. Elman 與 Jordan 的差別？**

Elman 回饋 previous hidden state，Jordan 回饋 previous output。

**16. Deep RNN 與 Bidirectional RNN 的差別？**

Deep RNN 增加 recurrent layers，Bidirectional RNN 增加反向讀取的 sequence path。兩者可以結合。

**17. BPTT 為什麼容易遇到 Vanishing／Exploding Gradients？**

Gradient 跨時間傳播時，會連乘 recurrent Jacobians，可能逐漸縮小或放大。

**18. 為什麼 CNN 較容易平行處理 sequence？**

同一層各位置直接從前一層的 local windows 計算，可以同時計算多個位置。

**19. 每一步成功率為 98%，20 步全部成功的機率是多少？**

在獨立且每一步都必須成功的假設下

\[
0.98^{20}\approx0.668
\]

約 66.8%。

**20. 13.5 GB 的 4-bit 權重，是否足以斷定 13.5 GB 記憶體能執行模型？**

還需要估計 activations、KV cache 與 runtime overhead。

---

**十五、複習的實際順序**

建議用四輪完成這份講義。

1. **先理解主線。** 能解釋 One-hot → Fixed Embedding → Contextualized Embedding，以及為什麼需要 RNN。
2. **手算核心方法。** 自己建立一次 Co-occurrence Matrix、列 Skip-gram pairs、寫 Softmax／Negative Sampling／GloVe，並算 RNN dimensions。
3. **解析所有 sentiment 難例。** 每句都問 entity、aspect、holder、time、polarity，以及是否涉及 negation、condition、sarcasm、comparison 或 desire。
4. **閉卷作答上面的 20 題。** 每題除了答案，再用兩三句解釋理由。無法解釋的地方就回到對應頁碼重讀。

這份教學已涵蓋各段的實質概念與例題。研究社群的會議日期表、逐 track 統計，以及展示截圖採解讀方式整理，沒有逐格轉錄。影片播放內容與老師口頭補充仍需要搭配課堂紀錄。

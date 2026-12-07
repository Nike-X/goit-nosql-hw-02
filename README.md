# Environment Setup

Для налаштування середовища виконайте наступні кроки (приклади команд наведено для Windows):

1. Клонуйте репозиторій (або розпакуйте ZIP архів) у окрему директорію. Відкрийте командний рядок у кореневій директорії проєкту.

2. Завантажте [arXiv Dataset з Kaggle](https://www.kaggle.com/datasets/Cornell-University/arxiv), розпакуйте архів та помістіть файл `arxiv-metadata-oai-snapshot.json` у кореневу директорію проєкту. Альтернативний варіант - завантаження та розпакування через Kaggle CLI після встановлення залежностей (крок 5).

3. Створіть обліковий запис у [Pinecone](https://www.pinecone.io/) (достатньо тарифу Starter) та API-ключ. Створіть файл `.env` у кореневій директорії проєкту та додайте до нього API-ключ:

   ```dotenv
   PINECONE_API_KEY=your-api-key-here
   ```

4. Створіть віртуальне оточення Python (Python 3.13.13 або новіший):

   ```powershell
   python.exe -m venv .venv
   ```

5. Встановіть необхідні залежності з файлу `requirements.txt`, використовуючи Python з локального віртуального оточення:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -r requirements.txt
   ```

6. Якщо датасет ще не завантажено, за потреби встановіть Kaggle CLI (`.\.venv\Scripts\python.exe -m pip install kaggle`), налаштуйте авторизацію Kaggle та виконайте команду у кореневій директорії проєкту. Параметр `--unzip` забезпечує автоматичне розпакування архіву:

   ```powershell
   .\.venv\Scripts\kaggle.exe datasets download -d Cornell-University/arxiv --unzip
   ```

   Переконайтесь, що файл `arxiv-metadata-oai-snapshot.json` знаходиться у кореневій директорії проєкту. Якщо датасет вже завантажено та розпаковано вручну, пропустіть цей крок.

7. Послідовно виконайте скрипти:

   ```powershell
   .\.venv\Scripts\python.exe .\scripts\01_prepare_data.py
   .\.venv\Scripts\python.exe .\scripts\02_embed.py
   .\.venv\Scripts\python.exe .\scripts\03_load_to_pinecone.py
   .\.venv\Scripts\python.exe .\scripts\04_search.py
   .\.venv\Scripts\python.exe .\scripts\05_chunking.py
   ```

   При першому запуску моделі необхідно завантажити її файли з Hugging Face. Генерація ембеддингів може зайняти значний час.

Файл `.env`, вихідний JSONL-файл, архів `arxiv.zip` (за наявності), директорії `.venv/`, `data/` та `embeddings/` не слід додавати до репозиторію. При повторному запуску скриптів завантаження існуючі записи з тими самими ID оновлюються. При зміні вибірки або параметрів chunking необхідно переконатись, що в індексах не залишились записи від попередніх запусків.

# Part 1: Data Preparation and Embeddings

## Data Preparation

Скрипт `01_prepare_data.py` читає вихідний JSONL-файл, пропускає записи без заголовка або анотації та зберігає перші 10 000 валідних записів у `data/arxiv_subset.parquet`. Рік визначається за першою версією статті (за її відсутності - за `update_date`), категорія - за першою категорією у списку категорій.

У підготовленій вибірці всі статті датовані 2007 роком. Переважають статті з астрономії, фізики та математики. Для виконання роботи використано саме вибірку, отриману за алгоритмом із завдання, без додаткової стратифікації.

### Execution Results

```text
Papers loaded:10000

TOP-10 categories:
category
astro-ph              1838
hep-th                 680
hep-ph                 671
quant-ph               564
gr-qc                  350
cond-mat.mes-hall      307
cond-mat.str-el        292
cond-mat.mtrl-sci      291
cond-mat.stat-mech     271
math.AG                209
Name: count, dtype: int64

Years:
year
2007    10000
Name: count, dtype: int64

Record example:
{'id': '0704.0001', 'title': 'Calculation of prompt diphoton production cross sections at Tevatron and\n  LHC energies', 'abstract': 'A fully differential calculation in perturbative quantum chromodynamics is\npresented for the production of massive photon pairs at hadron colliders. All\nnext-to-leading order perturbative contributions from quark-antiquark,\ngluon-(anti)quark, and gluon-gluon subprocesses are included, as well as\nall-orders resummation of initial-state gluon radiation valid at\nnext-to-next-to-leading logarithmic accuracy. The region of phase space is\nspecified in which the calculation is most reliable. Good agreement is\ndemonstrated with data from the Fermilab Tevatron, and predictions are made for\nmore detailed tests with CDF and DO data. Predictions are shown for\ndistributions of diphoton pairs produced at the energy of the Large Hadron\nCollider (LHC). Distributions of the diphoton pairs from the decay of a Higgs\nboson are contrasted with those produced from QCD processes at the LHC, showing\nthat enhanced sensitivity to the signal can be obtained with judicious\nselection of events.', 'authors': 'Bal├бzsC., BergerE. L., NadolskyP. M., YuanC. -P.', 'year': 2007, 'category': 'hep-ph'}

Saved at <project_dir>/data/arxiv_subset.parquet
```

Локальний абсолютний шлях у виводі скорочено. У полі `authors` прикладу запису є спотворені символи, ймовірно через кодування консольного виводу. Це не є підтвердженням помилки в Parquet-файлі.

## Theoretical Questions

### Question 1

Чим Pinecone відрізняється від Qdrant і Chroma за моделлю розгортання, ліцензією і продуктивністю? У якому сценарії доцільно обрати кожен із них?

### Answer 1

- **Pinecone** - пропрієтарний керований хмарний сервіс. Не потрібно самостійно розгортати та обслуговувати сервери, а масштабування інфраструктури забезпечує провайдер. Доцільний для швидкого запуску застосунків із векторним пошуком без необхідності адмініструвати БД.
- **Qdrant** - векторна БД з відкритим вихідним кодом (Apache 2.0), яку можна розгорнути локально, на власному сервері або використовувати як керований хмарний сервіс. Підтримує ефективний пошук із фільтрацією за метаданими. Доцільний, коли потрібен контроль над інфраструктурою, даними та параметрами індексації.
- **Chroma** - БД з відкритим вихідним кодом (Apache 2.0), яку можна використовувати локально, у режимі client-server або через Chroma Cloud. Особливо зручна для прототипів, локальних експериментів та невеликих RAG-застосунків, хоча також має розподілений варіант розгортання.

Продуктивність залежить від розміру набору даних, ресурсів, параметрів індексу, фільтрів та вимог до точності пошуку. Pinecone спрощує масштабування, Qdrant дає більше контролю над налаштуваннями, а локальна Chroma дозволяє уникнути мережевих затримок. Без однакових умов тестування неможливо однозначно визначити найшвидшу БД.

Джерела: [Pinecone](https://www.pinecone.io/pricing/), [Qdrant](https://qdrant.tech/lp/open-source/), [Chroma](https://github.com/chroma-core/chroma).

### Question 2

Чому для пошуку по наукових текстах обрана модель `specter2_base`, а не універсальна `all-MiniLM-L6-v2`?

### Answer 2

SPECTER2 орієнтована на наукові тексти. Базова модель навчалась на трійках наукових статей, сформованих на основі зв'язків цитування. Далі спеціалізовані адаптери навчались на задачах SciRepEval. У [картці моделі](https://huggingface.co/allenai/specter2_base) наведені наступні формати задач: “Classification”, “Regression”, “Proximity (Retrieval)”, “Adhoc Search”. Це дозволяє враховувати тематичну близькість наукових статей. `all-MiniLM-L6-v2` є універсальною моделлю для представлення речень та коротких текстів, має меншу розмірність ембеддингів (384 замість 768) і може бути більш економною за ресурсами, але не має аналогічної спеціалізації на зв'язках між науковими публікаціями.

Відповідно до завдання використано `specter2_base` через `SentenceTransformer` без додаткових адаптерів. Для спеціалізованого пошуку автори моделі рекомендують proximity-адаптер (`allenai/specter2`) для статей та `specter2_adhoc_query` для коротких запитів. Перевага SPECTER2 над MiniLM у цій роботі експериментально не перевірялась.

Джерело для порівняння: [all-MiniLM-L6-v2](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2).

### Question 3

Що написано у картці моделі про рекомендовану метрику схожості? Чому це важливо при створенні індексу?

### Answer 3

У картці `allenai/specter2_base` конкретна рекомендована метрика (cosine, dot product або L2) явно не вказана. При виборі метрики необхідно враховувати спосіб навчання та нормалізацію ембеддингів, оскільки від метрики залежить ранжування результатів. У цій роботі для індексів обрана метрика `euclidean`. Оскільки ембеддинги статей та запитів нормалізуються, для точного пошуку ранжування за L2, cosine similarity та dot product математично еквівалентне (див. Part 6). Це також перевірено експериментально у Part 3.

## Embedding Generation

У скрипті `02_embed.py` для кожної статті заголовок та анотація об'єднуються у рядок у форматі `title + " [SEP] " + abstract`. Ембеддинги генеруються батчами по 64 елементи з використанням `normalize_embeddings=True` та зберігаються у `embeddings/embeddings.npy`. Очікувана розмірність масиву для 10 000 статей - `(10000, 768)`, L2-норма кожного ненульового нормалізованого вектора близька до 1.

### Execution Results

```text
No sentence-transformers model found with name allenai/specter2_base. Creating a new one with mean pooling.
Reading and preprocessing data...
Preparing embedding model, it may take some time...
Embedding sentences...
Batches: 100%|████████████████████████████████████████████████████████████████████| 157/157 [1:04:45<00:00, 24.75s/it]
Total number of embedded sentences: 10000
Embedding dimension: 768
Euclidean (L2) norm of the first embedding: 1.0
Embeddings successfully saved as <project_dir>/embeddings/embeddings.npy
```

Отримано 10 000 ембеддингів розмірністю 768. L2-норма першого ембеддингу дорівнює 1.0, що відповідає очікуваному результату нормалізації. Масив збережено у `embeddings/embeddings.npy`. Локальний абсолютний шлях у виводі скорочено.

### Question 4

Чому при використанні нормалізованих ембеддингів cosine similarity еквівалентна dot product?

### Answer 4

Косинусна схожість двох ненульових векторів визначається як:

$$
\cos(x,y)=\frac{x\cdot y}{\|x\|_2\|y\|_2}
$$

При нормалізації обох векторів їх норми дорівнюють 1, відповідно знаменник дорівнює 1 і `cosine similarity` дорівнює `dot product`. На практиці можливі незначні відмінності через похибки обчислень з плаваючою точкою.

# Part 2: Data Loading and Metadata

Скрипт `03_load_to_pinecone.py` створює serverless індекс `arxiv-papers` (AWS, `us-east-1`, dimension = 768, metric = `euclidean`), якщо він ще не існує. Дані читаються з Parquet та NPY файлів. Для кожного вектора формується унікальний ID `paper_<номер>` та метадані:

| Поле       | Опис                       |
| ---------- | -------------------------- |
| `arxiv_id` | Оригінальний ID статті     |
| `title`    | Заголовок                  |
| `abstract` | Анотація (до 500 символів) |
| `authors`  | Автори (до 200 символів)   |
| `year`     | Рік публікації             |
| `category` | Основна категорія          |

Обмеження розміру анотацій та списків авторів зменшує обсяг метаданих. Повна анотація залишається у Parquet-файлі та використовується при генерації ембеддингів. Вектори завантажуються батчами по 200 елементів через `upsert()`.

## Execution Results

```text
Connect to Pinecone and create arxiv-papers index, if not exists.
Done!

Prepare vectors for upsert...
Done!

Upserting vectors by 200 in each batch...
Upserted vectors: 100%|█████████████████████████████████████████████████████████| 10000/10000 [03:06<00:00, 53.74it/s]
Done!

Now index arxiv-papers contains 10000 vectors.
```

Після завантаження індекс містить 10 000 векторів, що відповідає кількості статей у вибірці.

# Part 3: Search Queries

Усі запити реалізовані у скрипті `04_search.py`. Для кодування запитів використовується та сама модель, що й для статей, з нормалізацією ембеддингів.

## Semantic Search

За запитом `teaching machines to recognize objects in pictures` виконується пошук TOP-5 статей без фільтрації за метаданими. Для кожної статті виводиться ID, score, заголовок, рік, категорія та скорочена анотація.

У результатах переважають статті, лише частково пов'язані із розпізнаванням об'єктів. Це може пояснюватись тематичним та часовим складом вибірки, а також використанням базової моделі без спеціалізованих пошукових адаптерів. Наявність TOP-5 результатів не гарантує їх релевантності.

### Execution Results (скорочено)

```text
Results for query 'teaching machines to recognize objects in pictures':

ID: paper_379 | Score: 0.3415
    Title: Capturing knots in polymers | Year: 2007.0 | Category: cond-mat.soft

    Abstract (cropped): This paper visualizes a knot reduction algorithm

ID: paper_3351 | Score: 0.3480
ID: paper_4116 | Score: 0.3492
ID: paper_611 | Score: 0.3638
ID: paper_3182 | Score: 0.3717
```

## Filtered Search

Для обох варіантів використовується запит `reinforcement learning`. У варіанті A застосовується фільтр `year >= 2022` та `category = cs.LG`, у варіанті B - `year < 2015`, без обмеження категорії.

У варіанті A результат порожній: у вихідній вибірці немає статей за 2022 рік або пізніше. У варіанті B отримано 5 статей, але оскільки усі статті датовані 2007 роком, цей фільтр не звужує область пошуку. Перша знайдена стаття (*Multi-Agent Modeling Using Intelligent Agents in the Game of Lerpa*) безпосередньо стосується reinforcement learning, що видно з анотації.

### Execution Results (скорочено)

```text
Results for query 'reinforcement learning' (year>=2022, category='cs.LG'):

Results for query 'reinforcement learning' (year<2015):

ID: paper_8967 | Score: 0.3090
    Title: Multi-Agent Modeling Using Intelligent Agents in the Game of Lerpa | Year: 2007.0 | Category: cs.MA

    Abstract (cropped): Game theory has many limitations implicit in its application. By utilizing
multiagent modeling, it is possible to solve a number of problems that are
unsolvable using traditional game theory. In this paper reinforcement learning
is applied to neural networks to create intelligent agents

ID: paper_2536 | Score: 0.3622
ID: paper_985 | Score: 0.3795
ID: paper_2139 | Score: 0.3967
ID: paper_4894 | Score: 0.3979
```

## Metrics Comparison

Для того самого запиту, що й у Semantic Search, локально розраховуються L2-distance, cosine similarity та dot product для всіх ембеддингів. Для відбору TOP-5 використовується `np.argpartition()`, а для їх сортування - `np.argsort()`. Для L2 відбираються найменші значення, для cosine similarity та dot product - найбільші. Локальні ID формуються у тому самому форматі, що й ID у Pinecone.

### Execution Results

```text
Execute local search for given query, using different proximity metrics (L2, cosine similarity, dot product)

===================================================
TOP 5 papers for 'teaching machines to recognize objects in pictures' query (local search - L2 Euclidean distance):

ID: paper_379 | Title: Capturing knots in polymers | Euclidean distance: 0.5841802358627319
ID: paper_3351 | Title: Symbolic sensors : one solution to the numerical-symbolic interface | Euclidean distance: 0.5899059176445007
ID: paper_4116 | Title: The Mathematics | Euclidean distance: 0.5909700989723206
ID: paper_611 | Title: Modeling the field of laser welding melt pool by RBFNN | Euclidean distance: 0.6032384634017944
ID: paper_3182 | Title: Python for Education: Computational Methods for Nonlinear Systems | Euclidean distance: 0.6095423102378845
===================================================
TOP 5 papers for 'teaching machines to recognize objects in pictures' query (local search - Cosine similaruty):

ID: paper_379 | Title: Capturing knots in polymers | Cosine similarity: 0.8293668031692505
ID: paper_3351 | Title: Symbolic sensors : one solution to the numerical-symbolic interface | Cosine similarity: 0.8260055184364319
ID: paper_4116 | Title: The Mathematics | Cosine similarity: 0.8253772258758545
ID: paper_611 | Title: Modeling the field of laser welding melt pool by RBFNN | Cosine similarity: 0.818051815032959
ID: paper_3182 | Title: Python for Education: Computational Methods for Nonlinear Systems | Cosine similarity: 0.8142291307449341
===================================================
TOP 5 papers for 'teaching machines to recognize objects in pictures' query (local search - Dot product):

ID: paper_379 | Title: Capturing knots in polymers | Dot product: 0.8293668031692505
ID: paper_3351 | Title: Symbolic sensors : one solution to the numerical-symbolic interface | Dot product: 0.8260055184364319
ID: paper_4116 | Title: The Mathematics | Dot product: 0.825377345085144
ID: paper_611 | Title: Modeling the field of laser welding melt pool by RBFNN | Dot product: 0.818051815032959
ID: paper_3182 | Title: Python for Education: Computational Methods for Nonlinear Systems | Dot product: 0.8142291307449341
```

## Theoretical Questions

### Question 1

Чи збігаються TOP-5 для cosine і dot product і чому?

### Answer 1

Так, за всіма трьома локальними метриками та у Pinecone отримано однакові 5 статей в однаковому порядку. Для cosine та dot product це пояснюється нормалізацією ембеддингів. Значення cosine similarity та dot product також практично збігаються: для `paper_4116` відмінність становить близько $1.19\cdot10^{-7}$, що відповідає похибці чисельних обчислень.

### Question 2

Чи відрізняються результати для L2 і чому?

### Answer 2

Склад та порядок TOP-5 не відрізняються. Для одиничних векторів зменшення L2-distance відповідає збільшенню cosine similarity, тому порядок ранжування зберігається. Самі числові значення метрик різні. Наприклад, для `paper_379` локальне L2-distance становить приблизно 0.584180, cosine similarity - 0.829367, а score у Pinecone - 0.3415 (близький до квадрата локальної L2-distance, приблизно 0.341267). Незначні розбіжності між score та квадратом локальної L2-distance не змінюють порядок TOP-5; їх точну причину в межах роботи не встановлено.

### Question 3

Що сталося б, якби ембеддинги не були нормалізовані?

### Answer 3

Cosine similarity враховує кут між векторами незалежно від їх довжини. Dot product залежить від довжин обох векторів, а L2-distance - від їх довжин та взаємного напрямку. Якщо довжини ембеддингів документів різні, ранжування за цими метриками може відрізнятись: наприклад, великий за нормою вектор може мати більший dot product, навіть якщо його напрямок менш близький до напрямку вектора запиту. При однаковій нормі всіх документів ранжування для фіксованого ненульового запиту залишається еквівалентним.

# Part 4: Chunking

У скрипті `05_chunking.py` відбираються 30 статей із найдовшими анотаціями (за кількістю символів). Для них реалізовано дві стратегії chunking:

- **Fixed-size chunking** - поділ на чанки по 100 слів із перекриттям у 20 слів. Крок між початками чанків становить 80 слів.
- **Semantic chunking** - поділ тексту на речення за допомогою регулярного виразу та послідовне об'єднання речень до 100 слів, без overlap. Якщо окреме речення має більше 100 слів, воно розбивається на чанки фіксованого розміру без перекриття.

Для кожного чанка зберігаються `arxiv_id`, `title`, `chunk_text`, `chunk_index`, `year` та `category`. ID формується з ID статті, назви стратегії та номера чанка. Ембеддинги генеруються для `title + " [SEP] " + chunk_text` з нормалізацією та завантажуються в окремі індекси `arxiv-chunks-fixed` та `arxiv-chunks-semantic` (768 вимірів, `euclidean`).

## Execution Results

```text
fixed: 119 chunks | Words per chunk: min=31, max=100, avg=88.9
semantic: 118 chunks | Words per chunk: min=18, max=100, avg=74.6

Preparing embeddings for arxiv-chunks-fixed...
Batches: 100%|██████████████████████████████████████████████████████████████████████████| 2/2 [00:31<00:00, 15.89s/it]
Uploading 119 vectors to arxiv-chunks-fixed...
Upserted vectors: 100%|█████████████████████████████████████████████████████████████| 119/119 [00:03<00:00, 34.95it/s]
Done!
Index arxiv-chunks-fixed contains 119 vectors.

Preparing embeddings for arxiv-chunks-semantic...
Batches: 100%|██████████████████████████████████████████████████████████████████████████| 2/2 [00:29<00:00, 14.52s/it]
Uploading 118 vectors to arxiv-chunks-semantic...
Upserted vectors: 100%|█████████████████████████████████████████████████████████████| 118/118 [00:04<00:00, 25.31it/s]
Done!
Index arxiv-chunks-semantic contains 118 vectors.
```

| Параметр                  | Fixed-size | Semantic |
| ------------------------- | ----------:| --------:|
| Кількість чанків          | 119        | 118      |
| Мінімальний розмір, слів  | 31         | 18       |
| Максимальний розмір, слів | 100        | 100      |
| Середній розмір, слів     | 88.9       | 74.6     |

Приклади границь перших двох чанків статті `0705.3846` (скорочений вивід):

```text
0705.3846_fixed_0 | ... the MS of 5e40 ergs/s at day 20. The details of SN 1987A strongly suggest that it resulted from a merger of
0705.3846_fixed_1 | of 5e40 ergs/s at day 20. The details of SN 1987A strongly suggest that it resulted from a merger of 2 stellar cores of a common envelope (CE) binary, i.e. a "double-degenerate" (DD)-initiated SN, ...
0705.3846_semantic_0 | ... particles traveling at 0.8 c, and an upper limit for the optical luminosity of the MS of 5e40 ergs/s at day 20.
0705.3846_semantic_1 | The details of SN 1987A strongly suggest that it resulted from a merger of 2 stellar cores of a common envelope (CE) binary, i.e. a "double-degenerate" (DD)-initiated SN, and is thus the Rosetta Stone ...
```

Для обох індексів виконано три однакові пошукові запити. Нижче наведено скорочений вивід (ID та score всіх TOP-5 чанків для кожного запиту).

```text
===================================================
Query: quantum mechanics and particle interactions
Fixed-size chunking:
ID: 0705.1932_fixed_0 | Score: 0.3024
ID: 0705.1932_fixed_1 | Score: 0.4136
ID: 0705.1932_fixed_2 | Score: 0.4214
ID: 0705.4643_fixed_3 | Score: 0.4485
ID: 0705.1045_fixed_0 | Score: 0.4642
Semantic chunking:
ID: 0705.1932_semantic_0 | Score: 0.2939
ID: 0705.1932_semantic_1 | Score: 0.3989
ID: 0705.1932_semantic_2 | Score: 0.4223
ID: 0705.4643_semantic_3 | Score: 0.4561
ID: 0705.1045_semantic_0 | Score: 0.4661
===================================================
Query: the evolution of galaxies and stars
Fixed-size chunking:
ID: 0704.3915_fixed_0 | Score: 0.4058
ID: 0704.3068_fixed_3 | Score: 0.4195
ID: 0704.3915_fixed_1 | Score: 0.4199
ID: 0704.3068_fixed_0 | Score: 0.4394
ID: 0704.3915_fixed_2 | Score: 0.4405
Semantic chunking:
ID: 0704.3068_semantic_3 | Score: 0.4124
ID: 0704.3915_semantic_1 | Score: 0.4195
ID: 0704.3915_semantic_0 | Score: 0.4315
ID: 0704.3068_semantic_0 | Score: 0.4357
ID: 0704.3611_semantic_0 | Score: 0.4373
===================================================
Query: mathematical models of complex systems
Fixed-size chunking:
ID: 0705.1932_fixed_0 | Score: 0.3346
ID: 0705.1932_fixed_1 | Score: 0.3685
ID: 0705.1045_fixed_3 | Score: 0.4034
ID: 0704.0799_fixed_0 | Score: 0.4196
ID: 0706.1079_fixed_3 | Score: 0.4362
Semantic chunking:
ID: 0705.1932_semantic_0 | Score: 0.3339
ID: 0705.1932_semantic_1 | Score: 0.3692
ID: 0705.1045_semantic_3 | Score: 0.4032
ID: 0704.0799_semantic_0 | Score: 0.4126
ID: 0705.0165_semantic_3 | Score: 0.4251
```

## Theoretical Questions

### Question 1

Яка стратегія дає більш осмислені чанки?

### Answer 1

Semantic chunking зазвичай формує більш цілісні чанки, оскільки враховує границі речень. Наприклад, для статті `0705.3846` перший semantic chunk закінчується завершеним реченням, а наступний починається з нового речення. При цьому якість пошуку не обов'язково буде вищою. У наших експериментах для запиту про квантову механіку обидві стратегії знайшли ті самі три статті, а для запиту про еволюцію галактик semantic chunking додатково знайшов статтю про утворення зірок (`0704.3611`). У цілому результати схожі, і трьох запитів недостатньо для однозначного висновку про перевагу однієї стратегії.

### Question 2

Чи є випадки розрізаних речень і як це впливає на ембеддинги?

### Answer 2

Так. Наприклад, у статті `0705.3846` при fixed-size chunking перший чанк закінчується на “a merger of”, тобто всередині речення. У наступному чанку частина попереднього тексту повторюється за рахунок overlap. При semantic chunking це речення переходить до наступного чанка повністю. Розрив речення може призвести до втрати контексту і, відповідно, до менш точного представлення змісту в ембеддингу. Semantic chunking зменшує кількість таких випадків, але не виключає їх при розбитті дуже довгих речень або помилковому визначенні їх границь.

### Question 3

Як розмір overlap впливає на кількість чанків і покриття тексту?

### Answer 3

При збільшенні overlap зменшується крок між чанками і, за інших рівних умов, може збільшуватись їх кількість. Overlap допомагає зберігати контекст на границях чанків, але збільшує обсяг тексту для кодування та може призводити до появи декількох схожих чанків однієї статті у результатах пошуку. У поточному експерименті fixed-size chunking має 119 чанків, з яких 89 є наступними чанками в межах статті. При overlap у 20 слів додатково обробляється `89 * 20 = 1780` повторних входжень слів (приблизно 20% від обсягу вихідних анотацій). Semantic chunking дає 118 чанків без перекриття. Обидва алгоритми покривають весь вихідний текст; overlap не потрібний для повноти покриття, але допомагає зберегти контекст. В експерименті одночасно змінюються спосіб розбиття і overlap, тому різницю в кількості чанків не можна пояснити лише перекриттям.

# Part 6: Analysis and Conclusions

## Question 1

Семантичний пошук vs пошук за ключовими словами.

## Answer 1

Семантичний пошук доцільний для запитів природною мовою, коли користувач описує поняття іншими словами, ніж ті, що є у документі. Наприклад, запит `the evolution of galaxies and stars` повернув статті про моделювання зоряних популяцій та визначення віку зірок. При цьому запит про розпізнавання об'єктів дав лише частково релевантні результати, що демонструє залежність якості пошуку від моделі та складу корпусу. Пошук за ключовими словами (наприклад, BM25) може бути кращим, коли необхідно знайти точний термін, абревіатуру, назву методу або конкретне ім'я (якщо воно входить до індексованого тексту). Загальне правило: для пошуку за змістом та перефразуваннями доцільно використовувати семантичний пошук, для точних збігів - пошук за ключовими словами. BM25 у цій роботі не тестувався, тому порівняння з ним є теоретичним.

## Question 2

Вплив розміру чанка на якість пошуку.

## Answer 2

Занадто маленький чанк (10–15 слів) може містити окремі терміни, але не містити достатнього контексту для розуміння зв'язків між ними. Крім того, збільшиться кількість векторів. Занадто великий чанк (500 і більше слів) може містити декілька різних тем, через що ембеддинг буде менш специфічним щодо конкретного запиту. Також слід враховувати максимальну довжину вхідних даних моделі (512 токенів для SPECTER2): при перевищенні ліміту частина тексту може бути обрізана. Універсального оптимального розміру немає - він залежить від типу документів, моделі, запитів та потреби у збереженні контексту. У поточній роботі обрано 100 слів як початковий розмір.

## Question 3

Що сталося б, якби ми створили індекс Pinecone з метрикою `euclidean`, але використовували нормалізовані вектори?

## Answer 3

Для двох векторів $x$ та $y$ квадрат евклідової відстані дорівнює:

$$
\|x-y\|_2^2=(x-y)\cdot(x-y)=\|x\|_2^2+\|y\|_2^2-2(x\cdot y)
$$

Для одиничних векторів $\|x\|_2=\|y\|_2=1$ та $x\cdot y=\cos(x,y)$, тому:

$$
\|x-y\|_2^2=2-2\cos(x,y)
$$

$$
\|x-y\|_2=\sqrt{2-2\cos(x,y)}
$$

Таким чином, чим більше cosine similarity, тим менше L2-distance. При точному пошуку використання `euclidean` замість `cosine` для нормалізованих векторів не змінює порядок ранжування (за винятком можливих відмінностей при рівних значеннях або чисельних похибках). У поточній роботі саме такий індекс і використовується, а результати Part 3 підтверджують еквівалентність ранжування для виконаного запиту. При наближеному пошуку можливі додаткові відмінності.

## Question 4

Обмеження Pinecone Starter та масштабування до 10 мільйонів статей.

## Answer 4

Згідно з [актуальними умовами Pinecone Starter](https://www.pinecone.io/pricing/) (грудень 2026 року), тариф дозволяє створити до 5 індексів, зберігати до 2 GB даних та має місячні ліміти на читання (1 млн RU) та запис (2 млн WU). Доступний регіон `us-east-1` (AWS). Для поточної роботи достатньо трьох індексів: одного для статей та двох для чанків, ліміти не завадили виконанню цих експериментів.

Для 10 мільйонів статей лише вектори розмірністю 768 у форматі float32 потребуватимуть `10 000 000 * 768 * 4 = 30.72 GB` (без метаданих та накладних витрат індексу). Starter буде недостатньо. Для такого обсягу доцільно перейти на платний тариф із відповідною місткістю або розглянути самостійно розгорнуту векторну БД. Також необхідно організувати потокове читання даних, батчеву генерацію ембеддингів (за можливості на GPU), поступове завантаження векторів та зберігання повних текстів окремо від індексу. Параметри індексації та розподілу даних варто обирати на основі вимог до швидкості, точності та вартості пошуку.

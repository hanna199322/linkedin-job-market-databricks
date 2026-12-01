# LinkedIn Job Market 2023–2024: A Big Data Pipeline in Databricks

**MADSC102 – Unlocking the Power of Big Data · Final Exam · EU Business School Munich**

An end-to-end Big Data project that turns **123,849 raw LinkedIn job postings** into clean Delta tables, SQL insights, an interactive dashboard and a salary prediction model, all built in **Databricks**.

**Main result:** salary is driven mostly by **seniority and industry**, healthcare hires the most, tech pays the most, and only **29% of job postings show a salary at all**.

![Dashboard](images/dashboard.png)

---

## Contents

1. [Project overview](#1-project-overview)
2. [Architecture](#2-architecture-the-medallion-pipeline)
3. [Step 1: Ingestion](#3-step-1-ingestion-notebook-01_ingestion)
4. [Step 2: Cleaning](#4-step-2-cleaning-notebook-02_cleaning)
5. [Step 3: SQL analysis](#5-step-3-sql-analysis-notebook-03_sql_analysis)
6. [Step 4: Notebook exploration](#6-step-4-notebook-exploration-notebook-04_exploration)
7. [Step 5: Dashboard](#7-step-5-dashboard-databricks-aibi-dashboard)
8. [Step 6: Machine learning bonus](#8-step-6-machine-learning-bonus-notebook-05_ml_salary_prediction)
9. [Key findings](#9-key-findings)
10. [Limitations and next steps](#10-limitations-and-next-steps)
11. [Key terms in simple words](#11-key-terms-in-simple-words)
12. [Repository structure and how to reproduce](#12-repository-structure-and-how-to-reproduce)

---

## 1. Project overview

The topic is **HR and talent analytics**. Recruiters and HR teams use this kind of analysis to set competitive salaries and plan hiring.

**Business questions**

1. Which jobs, skills and industries are most in demand?
2. What drives salary: seniority, industry, location or remote work?
3. Can we predict a job's salary from its features?

| Item | Choice |
| --- | --- |
| Platform | Databricks Free Edition (serverless compute) |
| Data source | Option B: Kaggle CSV, [LinkedIn Job Postings (2023–2024)](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings), CC BY-SA 4.0 |
| Data size | 11 CSV files, main file about 500 MB, 123,849 postings |
| Languages | PySpark (Python) and SQL |
| Storage | Delta tables in Unity Catalog, schema `workspace.hr_project` |
| Outputs | 6 SQL queries, exploration notebook, AI/BI dashboard, MLlib salary model |

**Why Databricks?** It is free for students, it runs Apache Spark (which processes data in parallel across many machines), and it has storage, notebooks, SQL, dashboards and machine learning in one place.

---

## 2. Architecture: the medallion pipeline

Data moves through layers, and each layer is cleaner than the one before.

```mermaid
flowchart TD
    A["Kaggle CSV files<br/>11 files, ~500 MB, 123,849 postings"] --> B["Unity Catalog volume: raw_files<br/>files uploaded into workspace.hr_project"]
    B --> C["BRONZE: 11 Delta tables<br/>01_ingestion · exact raw copy, all columns as text"]
    C --> D["SILVER: 4 clean tables<br/>02_cleaning · data types, yearly salary, outliers, location"]
    D --> E["SQL + exploration<br/>03 and 04 notebooks"]
    D --> F["AI/BI dashboard<br/>3 KPIs, 3 filters, 2 charts"]
    D --> G["GOLD: ML model<br/>05_ml · gold_salary_predictions"]
```

**Why this design**

- **Raw data is never lost.** If a cleaning step is wrong, I can re-run it from bronze without downloading again.
- **Every step can be traced.** Each layer is a separate set of Delta tables, made by its own notebook.
- **It scales.** Spark runs the same code in parallel, so it would work on 500 GB as well as on 500 MB.

---

## 3. Step 1: Ingestion (notebook `01_ingestion`)

All 11 CSV files were loaded into 11 bronze Delta tables. The main table has exactly **123,849 rows**, the same number Kaggle reports.

**What I did**

1. Downloaded the dataset as a zip from Kaggle and unzipped it.
2. Created a schema (a folder for tables) and a volume (a folder for raw files) in Unity Catalog.
3. Uploaded the CSV files into the volume.
4. Read every CSV with PySpark and saved it as a Delta table called `bronze_<file name>`.

**Create the schema and the volume**

```sql
%sql
CREATE SCHEMA IF NOT EXISTS workspace.hr_project;
CREATE VOLUME IF NOT EXISTS workspace.hr_project.raw_files;
```

Databricks organises data as catalog → schema → table. The schema `hr_project` keeps all project tables together. The volume `raw_files` stores the original files inside Unity Catalog, so they are managed and secured like tables. `IF NOT EXISTS` means the code can run again without errors.

**Load every CSV into a bronze table**

```python
base = "/Volumes/workspace/hr_project/raw_files"
schema = "workspace.hr_project"

files = [f for f in dbutils.fs.ls(base) if f.name.endswith(".csv")]

for f in files:
    table_name = "bronze_" + f.name.replace(".csv", "")
    df = (spark.read
          .option("header", True)
          .option("multiLine", True)   # job descriptions contain line breaks
          .option("escape", '"')       # and quotes inside the text
          .csv(f.path))
    (df.write.mode("overwrite")
       .option("overwriteSchema", "true")
       .saveAsTable(f"{schema}.{table_name}"))
    print(f"{table_name:35} {spark.table(f'{schema}.{table_name}').count():>10,} rows  {len(df.columns)} cols")
```

Why each part:

- `dbutils.fs.ls(base)` lists all files in the volume, so **one loop handles all 11 files** with the same code.
- `header=True` uses the first line of the CSV as column names.
- `multiLine` and `escape` are the **most important options**. Job descriptions contain line breaks and quotation marks. Without them, Spark would split one posting into several broken rows.
- No `inferSchema`: every column is loaded as **text on purpose**. Bronze must be an exact, unchanged copy of the source. Data types are fixed later, in cleaning.
- `mode("overwrite")` makes the notebook safe to run again: it replaces the table instead of adding duplicate rows.
- `saveAsTable` saves the data as a Delta table.

| Bronze table | Rows | Columns |
| --- | ---: | ---: |
| bronze_postings | 123,849 | 31 |
| bronze_job_skills | 213,768 | 2 |
| bronze_company_specialities | 169,387 | 2 |
| bronze_job_industries | 164,808 | 2 |
| bronze_benefits | 67,943 | 3 |
| bronze_salaries | 40,785 | 8 |
| bronze_employee_counts | 35,787 | 4 |
| bronze_companies | 24,473 | 10 |
| bronze_company_industries | 24,375 | 2 |
| bronze_industries | 422 | 2 |
| bronze_skills | 35 | 2 |

---

## 4. Step 2: Cleaning (notebook `02_cleaning`)

Cleaning produced 4 silver tables: **123,849 clean postings**, of which **35,604 (28.75%)** have a valid yearly salary in USD.

### 4.1 Data quality check first

Before changing anything, I measured the problems.

```python
raw = spark.table("workspace.hr_project.bronze_postings")
print("Total rows:", raw.count())
print("Duplicate job_ids:", raw.count() - raw.select("job_id").distinct().count())
display(raw.select([F.sum(F.col(c).isNull().cast("int")).alias(c) for c in raw.columns]))
```

The last line counts the missing values in every column at once: `isNull()` gives true/false, `cast("int")` turns it into 1/0, and `sum` adds them up.

| Check | Result |
| --- | --- |
| Total rows | 123,849 |
| Duplicate job IDs | 0 |
| `max_salary` missing | 94,056 rows (76%) |
| `pay_period` missing | 87,776 rows |
| `company_name` missing | 1,719 rows |

### 4.2 Helper functions

```python
from pyspark.sql import functions as F
from pyspark.sql.window import Window

S = "workspace.hr_project"

def num(col, t="double"):
    return F.expr(f"try_cast({col} as {t})")

def save(df, name):
    df.write.mode("overwrite").option("overwriteSchema", "true").saveAsTable(f"{S}.{name}")
    print(f"{name}: {spark.table(f'{S}.{name}').count():,} rows")
```

`try_cast` converts text to a number, and a bad value becomes NULL instead of crashing the job. Serverless Databricks uses strict (ANSI) mode, where a normal `cast` of a bad value stops with an error. `save` writes a table and prints its row count, so every result is checked.

### 4.3 Cleaning the job postings

```python
multiplier = (F.when(F.col("pay_period") == "HOURLY", 2080)
               .when(F.col("pay_period") == "WEEKLY", 52)
               .when(F.col("pay_period") == "BIWEEKLY", 26)
               .when(F.col("pay_period") == "MONTHLY", 12)
               .when(F.col("pay_period") == "YEARLY", 1))

base_salary = F.coalesce(num("med_salary"),
                         (num("min_salary") + num("max_salary")) / 2,
                         num("max_salary"), num("min_salary"))

postings = (raw
    .withColumn("job_id",     num("job_id").cast("bigint"))
    .withColumn("company_id", num("company_id").cast("bigint"))
    .withColumn("views",      F.coalesce(num("views").cast("int"), F.lit(0)))
    .withColumn("applies",    F.coalesce(num("applies").cast("int"), F.lit(0)))
    .withColumn("listed_date", F.to_date(F.from_unixtime((num("listed_time") / 1000).cast("long"))))
    .withColumn("salary_yearly", F.round(base_salary * multiplier, 0))
    .withColumn("salary_yearly", F.when((F.col("currency") == "USD") &
                                        F.col("salary_yearly").between(10000, 1000000),
                                        F.col("salary_yearly")))
    .withColumn("has_salary", F.col("salary_yearly").isNotNull().cast("int"))
    .withColumn("experience_level", F.coalesce("formatted_experience_level", F.lit("Not specified")))
    .withColumn("work_type",        F.coalesce("formatted_work_type", F.lit("Unknown")))
    .withColumn("remote_allowed",   F.when(num("remote_allowed") == 1, 1).otherwise(0))
    .withColumn("state", F.regexp_extract("location", r",\s*([A-Z]{2})$", 1))
    .withColumn("state", F.when(F.col("state") == "", "Unknown").otherwise(F.col("state")))
    .withColumn("city",  F.regexp_extract("location", r"^([^,]+),\s*[A-Z]{2}$", 1))
    .withColumn("title", F.trim("title"))
    .withColumn("company_name", F.trim("company_name"))
    .withColumn("description_length", F.length("description"))
    .filter(F.col("job_id").isNotNull() & F.col("title").isNotNull())
    .dropDuplicates(["job_id"])
    .select("job_id", "company_id", "company_name", "title", "experience_level", "work_type",
            "remote_allowed", "location", "city", "state", "salary_yearly", "has_salary",
            "pay_period", "views", "applies", "listed_date", "description_length"))

save(postings, "silver_postings")
```

| Problem | What the code does | Why |
| --- | --- | --- |
| Every column was text | `try_cast` to `bigint`, `int`, `double`, `date` | You cannot calculate an average on text |
| Pay per hour, week, month or year | Convert to yearly: hourly × 2,080, weekly × 52, biweekly × 26, monthly × 12 | Otherwise $25/hour is compared with $90,000/year |
| Some postings have a median, others only min and max | `coalesce` takes the first value that exists | One consistent salary per posting |
| Other currencies and extreme values | Keep only USD between $10,000 and $1,000,000 | Removes outliers and typos |
| Missing experience level or work type | Fill with "Not specified" / "Unknown" | Keeps the rows and makes the gap visible |
| Remote field is 1 or empty | Empty becomes 0 | A clean yes/no flag that can be averaged |
| `listed_time` is Unix time in milliseconds | Divide by 1,000 and convert to a date | A readable date |
| Location is one text, "San Francisco, CA" | Regular expressions extract `city` and `state` | Enables analysis by state |
| Extra spaces in names | `trim()` | "Sales Manager " = "Sales Manager" |
| Possible duplicates and empty rows | `dropDuplicates`, `filter` | Data integrity |
| Very long description text | Replaced by `description_length` | Lighter table, useful information kept |

I also added `has_salary` (1 or 0), which makes it easy to filter postings with a salary and to calculate the share that show one.

### 4.4 The other silver tables

```python
companies = (spark.table(f"{S}.bronze_companies")
    .withColumn("company_id", num("company_id").cast("bigint"))
    .withColumn("company_size", num("company_size").cast("int"))
    .select("company_id", F.trim("name").alias("company_name"), "company_size", "city", "state", "country")
    .filter(F.col("company_id").isNotNull())
    .dropDuplicates(["company_id"]))

w = Window.partitionBy("company_id").orderBy(F.desc("time_recorded"))
employees = (spark.table(f"{S}.bronze_employee_counts")
    .withColumn("company_id", num("company_id").cast("bigint"))
    .withColumn("time_recorded", num("time_recorded"))
    .withColumn("rn", F.row_number().over(w))
    .filter("rn = 1")
    .select("company_id",
            num("employee_count").cast("int").alias("employee_count"),
            num("follower_count").cast("int").alias("follower_count")))
save(companies.join(employees, "company_id", "left"), "silver_companies")

job_skills = (spark.table(f"{S}.bronze_job_skills")
    .join(spark.table(f"{S}.bronze_skills"), "skill_abr")
    .select(num("job_id").cast("bigint").alias("job_id"), "skill_name")
    .dropDuplicates())
save(job_skills, "silver_job_skills")

job_industries = (spark.table(f"{S}.bronze_job_industries")
    .join(spark.table(f"{S}.bronze_industries"), "industry_id")
    .select(num("job_id").cast("bigint").alias("job_id"), "industry_name")
    .filter(F.col("industry_name").isNotNull())
    .dropDuplicates())
save(job_industries, "silver_job_industries")
```

A company has several employee-count records over time. The window function numbers them per company, newest first, and `rn = 1` keeps only the latest. The skills and industries tables only hold short codes, so they are joined with their lookup tables to get the full names.

| Silver table | Rows |
| --- | ---: |
| silver_postings | 123,849 |
| silver_job_skills | 213,768 |
| silver_job_industries | 164,708 |
| silver_companies | 24,473 |

---

## 5. Step 3: SQL analysis (notebook `03_sql_analysis`)

I wrote **6 SQL queries** (the exam asks for at least 2), each using a different technique. All six are in [`sql/analysis_queries.sql`](sql/analysis_queries.sql).

**Why the median?** Salaries are skewed: a few very high salaries pull the average up. The median (`percentile_approx(salary_yearly, 0.5)`) shows a more typical salary. Example: for "Not specified" the average is $95k but the median only $78k.

| Query | Question | SQL technique | Key result |
| --- | --- | --- | --- |
| Q1 | Most in-demand job titles | `GROUP BY`, `COUNT`, `ORDER BY`, `LIMIT` | Sales Manager: 673 postings, median $105k |
| Q2 | Salary by experience level | `WHERE`, `AVG`, median | Executive $195k vs entry level $52.5k |
| Q3 | Best-paying industries | `JOIN`, `HAVING` | Technology, Information & Internet: $146k |
| Q4 | Most requested skills | `JOIN` + subquery for % | Information Technology in 20.4% of postings |
| Q5 | Top states and remote share | Window `RANK() OVER` | California 11,484, Texas 10,271 |
| Q6 | Top 3 hiring companies per industry | CTE + `ROW_NUMBER() OVER (PARTITION BY ...)` | Liberty Healthcare leads healthcare with 1,108 |

**Q2: Salary by experience level**

```sql
SELECT experience_level,
       COUNT(*) AS postings_with_salary,
       ROUND(AVG(salary_yearly)) AS avg_salary,
       ROUND(percentile_approx(salary_yearly, 0.5)) AS median_salary
FROM workspace.hr_project.silver_postings
WHERE has_salary = 1
GROUP BY experience_level
ORDER BY median_salary DESC;
```

| Experience level | Postings with salary | Average | Median |
| --- | ---: | ---: | ---: |
| Executive | 381 | $202,318 | $195,000 |
| Director | 1,264 | $172,830 | $167,500 |
| Mid-Senior level | 12,752 | $114,289 | $108,160 |
| Not specified | 8,004 | $95,069 | $78,000 |
| Associate | 3,807 | $83,358 | $74,994 |
| Entry level | 9,031 | $65,210 | $52,500 |
| Internship | 365 | $53,161 | $48,880 |

**Q3: Best-paying industries (JOIN + HAVING)**

```sql
SELECT i.industry_name,
       COUNT(*) AS postings,
       ROUND(percentile_approx(p.salary_yearly, 0.5)) AS median_salary
FROM workspace.hr_project.silver_postings p
JOIN workspace.hr_project.silver_job_industries i ON p.job_id = i.job_id
WHERE p.has_salary = 1
GROUP BY i.industry_name
HAVING COUNT(*) >= 100
ORDER BY median_salary DESC
LIMIT 15;
```

The industry is stored in a separate table, so a `JOIN` on `job_id` connects each posting to its industry. `HAVING COUNT(*) >= 100` removes small industries, where a median would be unreliable. `WHERE` filters rows before grouping; `HAVING` filters groups after grouping.

**Q6: Top 3 hiring companies per industry (CTE + window functions)**

```sql
WITH counts AS (
  SELECT i.industry_name, p.company_name, COUNT(*) AS n
  FROM workspace.hr_project.silver_postings p
  JOIN workspace.hr_project.silver_job_industries i ON p.job_id = i.job_id
  WHERE p.company_name IS NOT NULL
  GROUP BY i.industry_name, p.company_name
),
ranked AS (
  SELECT *,
         ROW_NUMBER() OVER (PARTITION BY industry_name ORDER BY n DESC) AS rank_in_industry,
         SUM(n) OVER (PARTITION BY industry_name) AS industry_total
  FROM counts
)
SELECT industry_name, company_name, n AS postings, rank_in_industry
FROM ranked
WHERE rank_in_industry <= 3 AND industry_total >= 1000
ORDER BY industry_total DESC, rank_in_industry;
```

A CTE (`WITH ... AS`) splits a hard query into named, readable steps. `PARTITION BY industry_name` restarts the ranking for every industry. Unlike `GROUP BY`, a window function keeps every row and adds the rank as a new column.

---

## 6. Step 4: Notebook exploration (notebook `04_exploration`)

```python
df = spark.table("workspace.hr_project.silver_postings")
print("Rows:", df.count(), "| Columns:", len(df.columns))
df.printSchema()

display(df.select("salary_yearly", "views", "applies", "description_length").summary())

display(df.filter("has_salary = 1")
          .withColumn("salary_bucket", (F.floor(F.col("salary_yearly") / 20000) * 20000).cast("int"))
          .groupBy("salary_bucket").count().orderBy("salary_bucket"))

display(df.groupBy("work_type")
          .agg(F.count("*").alias("postings"),
               F.round(100 * F.avg("has_salary"), 1).alias("pct_with_salary"),
               F.round(F.avg("salary_yearly")).alias("avg_salary"))
          .orderBy(F.desc("postings")))

display(df.groupBy("remote_allowed")
          .agg(F.count("*").alias("postings"), F.round(F.avg("salary_yearly")).alias("avg_salary")))

sal = df.filter("has_salary = 1")
print("salary vs views:  ", round(sal.stat.corr("salary_yearly", "views"), 3))
print("salary vs applies:", round(sal.stat.corr("salary_yearly", "applies"), 3))
print("views vs applies: ", round(df.stat.corr("views", "applies"), 3))
```

- `printSchema()` proves the cleaning worked: `job_id` is `long`, `salary_yearly` is `double`, `listed_date` is `date` (in bronze, everything was `string`).
- `summary()` gives count, mean, standard deviation, min, quartiles and max in one call.
- Salary buckets of $20,000 show the shape of the salary distribution (a histogram).
- `stat.corr` calculates the Pearson correlation (−1 to +1; 0 = no linear relationship).

| Work type | Postings | With salary | Average salary |
| --- | ---: | ---: | ---: |
| Full-time | 98,814 | 29.2% | $99,355 |
| Contract | 12,117 | 30.8% | $103,034 |
| Part-time | 9,696 | 23.3% | $60,026 |
| Temporary | 1,190 | 32.3% | $74,402 |
| Internship | 983 | 23.3% | $54,487 |
| Volunteer | 562 | 0.5% | $46,788 |
| Other | 487 | 28.1% | $79,820 |

- Remote jobs (15,246 postings, 12%) average **$121,252** vs **$92,779** on-site: about **31% more**.
- Correlations: salary vs views **0.04**, salary vs applications **0.049** (almost zero), views vs applications **0.526** (moderate positive).

---

## 7. Step 5: Dashboard (Databricks AI/BI dashboard)

The dashboard **"LinkedIn Job Market 2023–2024"** has 3 KPIs, 3 filters and 2 charts.

```sql
-- Dataset "posting": one row per job posting
SELECT job_id, title, experience_level, work_type, remote_allowed,
       state, salary_yearly, has_salary, has_salary * 100 AS salary_pct,
       listed_date, company_name
FROM workspace.hr_project.silver_postings;

-- Dataset "industries": postings joined with the top 15 industries
SELECT i.industry_name, p.job_id, p.state, p.experience_level, p.work_type, p.salary_yearly
FROM workspace.hr_project.silver_postings p
JOIN workspace.hr_project.silver_job_industries i ON p.job_id = i.job_id
WHERE i.industry_name IN (
  SELECT industry_name FROM workspace.hr_project.silver_job_industries
  GROUP BY industry_name ORDER BY COUNT(*) DESC LIMIT 15);

-- Dataset "skills": postings joined with skills
SELECT s.skill_name, p.job_id, p.state, p.experience_level, p.work_type, p.salary_yearly
FROM workspace.hr_project.silver_postings p
JOIN workspace.hr_project.silver_job_skills s ON p.job_id = s.job_id;
```

All three datasets share `state`, `experience_level` and `work_type`, so **one filter controls every chart**.

| Widget | Type | Setting |
| --- | --- | --- |
| Total job postings | Counter | COUNT(job_id) = 123.85k |
| Average yearly salary (USD) | Counter | AVG(salary_yearly) = 96.61k |
| Share of postings with salary | Counter | AVG(salary_pct) = 28.75% |
| Average salary by experience level | Bar chart | X: experience_level, Y: AVG(salary_yearly) |
| Job postings by industry | Horizontal bar chart | Y: industry_name, X: COUNT(job_id) |
| State, Experience level, Work type | Filters | Same field in all three datasets |

---

## 8. Step 6: Machine learning bonus (notebook `05_ml_salary_prediction`)

A **Random Forest** predicts yearly salary with an average error of **$33,243**, **25% lower** than a baseline, and explains **32%** of salary variation (R² = 0.32).

```python
from pyspark.ml import Pipeline
from pyspark.ml.feature import StringIndexer, OneHotEncoder, VectorAssembler
from pyspark.ml.regression import LinearRegression, RandomForestRegressor
from pyspark.ml.evaluation import RegressionEvaluator

industry = (spark.table(f"{S}.silver_job_industries")
            .groupBy("job_id").agg(F.first("industry_name").alias("industry")))

data = (spark.table(f"{S}.silver_postings")
        .filter("has_salary = 1")
        .join(industry, "job_id", "left")
        .fillna({"industry": "Unknown"})
        .select("salary_yearly", "experience_level", "work_type",
                "state", "industry", "remote_allowed"))

train, test = data.randomSplit([0.8, 0.2], seed=42)

cats = ["experience_level", "work_type", "state", "industry"]
indexers = [StringIndexer(inputCol=c, outputCol=c + "_idx", handleInvalid="keep") for c in cats]
encoder = OneHotEncoder(inputCols=[c + "_idx" for c in cats],
                        outputCols=[c + "_vec" for c in cats], handleInvalid="keep")

lr_pipeline = Pipeline(stages=indexers + [
    encoder,
    VectorAssembler(inputCols=[c + "_vec" for c in cats] + ["remote_allowed"], outputCol="features"),
    LinearRegression(featuresCol="features", labelCol="salary_yearly")])

rf_pipeline = Pipeline(stages=indexers + [
    VectorAssembler(inputCols=[c + "_idx" for c in cats] + ["remote_allowed"], outputCol="features"),
    RandomForestRegressor(featuresCol="features", labelCol="salary_yearly",
                          numTrees=50, maxDepth=8, maxBins=512, seed=42)])

lr_model = lr_pipeline.fit(train)
rf_model = rf_pipeline.fit(train)
```

- **80/20 split:** the model learns on 80% and is tested on 20% it has never seen. `seed=42` makes it repeatable.
- **StringIndexer** turns text categories into numbers, because models only understand numbers.
- **OneHotEncoder** turns each category into 0/1 columns, so Linear Regression does not treat "category 3" as three times "category 1".
- **VectorAssembler** packs all features into one `features` column.
- **Pipeline** applies the exact same preparation to training and test data.
- **Baseline:** a model that always guesses the average training salary. A real model must beat it.

| Model (test set) | MAE | RMSE | R² |
| --- | ---: | ---: | ---: |
| Baseline (average) | $44,405 | $61,281 | 0.00 |
| Linear Regression | $33,276 | $50,559 | 0.319 |
| **Random Forest (best)** | **$33,243** | **$50,539** | **0.320** |

**MAE** = average miss in dollars · **RMSE** = like MAE but punishes big misses more · **R²** = share of salary differences explained (0 = nothing, 1 = everything).

| Feature (Random Forest importance) | Importance |
| --- | ---: |
| Experience level | 40.5% |
| Industry | 40.1% |
| State | 12.9% |
| Work type | 5.0% |
| Remote allowed | 1.6% |

**Interpretation:** seniority and industry explain about 80%. Remote work barely matters once the other features are known, so remote jobs pay more mainly because they tend to be senior tech roles: **correlation, not cause**. R² = 0.32 is modest because the model does not know the job title, skills or company size. Predictions are saved as the gold table `gold_salary_predictions`.

---

## 9. Key findings

1. **Seniority pays.** Executive median salary ($195,000) is **3.7×** the entry-level median ($52,500).
2. **Tech pays most.** Technology, Information & Internet has the highest median ($145,675).
3. **Healthcare hires most.** Hospitals & Health Care has the most postings (about 18,000).
4. **Remote jobs pay more, but not because of remote work.** +31% on average, explained mainly by seniority and industry.
5. **Salary transparency is low.** Only 35,604 of 123,849 postings (28.75%) show a salary.
6. **Where the jobs are.** California (11,484) and Texas (10,271).
7. **Pay does not attract more applications.** Correlation between salary and applications: 0.049.

---

## 10. Limitations and next steps

| Limitation | Effect | Next step |
| --- | --- | --- |
| Only 29% of postings show a salary | Salary results may not represent all jobs | Compare jobs with and without a salary |
| Mostly US data, 2023–2024 | Results do not transfer to other countries or years | Add data from other countries or years |
| Remote flag often left empty | Real remote share is probably higher than 12% | Detect "remote" in title and description |
| "Skills" are broad job-function categories | No detail on tools such as Python or Excel | Extract skills from description text |
| Model R² = 0.32 | Predictions are rough (average miss $33k) | Add job title, skills, company size; predict log(salary) |
| Pipeline runs by hand | New data needs a manual re-run | Schedule notebooks as a Databricks Job; track models with MLflow |

---

## 11. Key terms in simple words

| Term | Meaning |
| --- | --- |
| Big Data | Data too large or complex for normal tools; processed in parallel on many machines |
| Apache Spark / PySpark | The engine that splits processing across machines / its Python interface |
| Databricks | A cloud platform built around Spark, with notebooks, SQL, dashboards and ML |
| Serverless compute | Databricks starts and manages the machines automatically |
| Unity Catalog | Organises data as catalog → schema → table and controls access |
| Schema / Volume | A folder for tables / a folder for raw files |
| Delta table | Storage format with ACID transactions, schema enforcement and version history |
| ACID transactions | A write either completes fully or not at all |
| Medallion architecture | Bronze (raw) → silver (clean) → gold (business-ready) |
| `try_cast` | Converts a value; a bad value becomes NULL instead of an error |
| JOIN / CTE | Combine tables on a shared column / a named step inside one query |
| Window function | Calculates over a group of rows (rank) without collapsing them |
| Median | The middle value; less affected by extreme values than the average |
| Correlation | −1 to +1: how strongly two measures move together |
| Regression / Feature | A model that predicts a number / an input the model uses |
| MAE / RMSE / R² | Average miss / miss that punishes big errors / share of variation explained |

---

## 12. Repository structure and how to reproduce

```
linkedin-job-market-databricks/
├── README.md
├── notebooks/
│   ├── 01_ingestion.ipynb
│   ├── 02_cleaning.ipynb
│   ├── 03_sql_analysis.ipynb
│   ├── 04_exploration.ipynb
│   └── 05_ml_salary_prediction.ipynb
├── sql/
│   └── analysis_queries.sql
├── dashboard/
│   └── linkedin_job_market.lvdash.json
└── images/
    ├── dashboard.png
    └── dashboard_filtered.png
```

The raw data is not stored here (GitHub refuses files over 100 MB). Download it from [Kaggle](https://www.kaggle.com/datasets/arshkon/linkedin-job-postings).

**How to reproduce**

1. Create a free account at Databricks Free Edition.
2. Download and unzip the dataset from Kaggle.
3. Import the notebooks into your Databricks workspace.
4. Run the first cell of `01_ingestion`, then upload all CSV files into `workspace.hr_project.raw_files`.
5. Run the notebooks in order: `01` → `02` → `03` → `04` → `05`.
6. Import `dashboard/linkedin_job_market.lvdash.json` under Dashboards.

---

*Data: "LinkedIn Job Postings (2023–2024)" by Arsh Koneru and Zoey Yu Zou, Kaggle, CC BY-SA 4.0.*

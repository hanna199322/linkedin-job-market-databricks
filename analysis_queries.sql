-- =====================================================================
-- LinkedIn Job Market 2023-2024 — SQL Analysis
-- Platform: Databricks (Unity Catalog: workspace.hr_project)
-- Source tables: silver_postings, silver_job_industries, silver_job_skills
-- =====================================================================


-- Q1: Most in-demand job titles, with median yearly salary
SELECT title,
       COUNT(*) AS postings,
       ROUND(percentile_approx(salary_yearly, 0.5)) AS median_salary
FROM workspace.hr_project.silver_postings
GROUP BY title
ORDER BY postings DESC
LIMIT 15;


-- Q2: Salary by experience level (postings with a valid salary only)
SELECT experience_level,
       COUNT(*) AS postings_with_salary,
       ROUND(AVG(salary_yearly)) AS avg_salary,
       ROUND(percentile_approx(salary_yearly, 0.5)) AS median_salary
FROM workspace.hr_project.silver_postings
WHERE has_salary = 1
GROUP BY experience_level
ORDER BY median_salary DESC;


-- Q3: Best-paying industries (JOIN + HAVING)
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


-- Q4: Most requested skills (JOIN + subquery for percentage)
SELECT s.skill_name,
       COUNT(*) AS postings,
       ROUND(100 * COUNT(*) / (SELECT COUNT(*) FROM workspace.hr_project.silver_postings), 1) AS pct_of_postings,
       ROUND(AVG(p.salary_yearly)) AS avg_salary
FROM workspace.hr_project.silver_job_skills s
JOIN workspace.hr_project.silver_postings p ON s.job_id = p.job_id
GROUP BY s.skill_name
ORDER BY postings DESC;


-- Q5: Top states with remote share and ranking (window function)
SELECT state,
       COUNT(*) AS postings,
       ROUND(100 * AVG(remote_allowed), 1) AS remote_pct,
       ROUND(percentile_approx(salary_yearly, 0.5)) AS median_salary,
       RANK() OVER (ORDER BY COUNT(*) DESC) AS rank_by_postings
FROM workspace.hr_project.silver_postings
WHERE state <> 'Unknown'
GROUP BY state
ORDER BY rank_by_postings
LIMIT 15;


-- Q6: Top 3 hiring companies per large industry (CTE + window functions)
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

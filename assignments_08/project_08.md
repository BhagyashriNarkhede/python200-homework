I successfully created the `weather_raw` and `weather_enriched` tables in my Supabase project and verified their columns in Table Editor. I also disabled Row Level Security (RLS) on both tables as instructed.

### Part B: Cloud Cost Analysis

### Part B: Cloud Cost Analysis

Scenario A, using a `t3.micro` EC2 instance for 160 hours per month, costs **$1.66 per month**. 
Scenario B, using a `p3.2xlarge` GPU EC2 instance, an RDS MySQL `db.m5.large` database, and 1 TB of S3 Standard storage, costs **$2,393.68 per month**. I was surprised by the large difference between the two scenarios, especially the high cost of the GPU instance. This comparison helped me understand that GPU instances are useful for workloads that need powerful computing, such as machine learning and heavy data processing. However, for simple applications and lightweight workloads, a smaller instance like `t3.micro` is a much more affordable choice.

Project video link.

https://youtu.be/J7YJ0oKBXTs

## Part 1: Cloud Concepts
## 1: What is the core economic model of cloud computing, and how does it differ from owning your own servers?

# Answer:### Cloud Concepts Question 1

Cloud computing follows a pay-as-you-go model, where users pay for the computing resources they use instead of purchasing and maintaining their own physical servers. With traditional servers, organizations must purchase hardware, manage maintenance, and pay for operating costs. Cloud computing allows organizations to increase or decrease resources based on their needs.

### Cloud Concepts Question 2

### What is the difference between vertical scaling and horizontal scaling? Give a concrete example of when you might choose each.

## Answer
Vertical scaling means increasing the resources of an existing server, such as adding more CPU power or RAM. For example, I would choose vertical scaling when a database server needs more memory to handle larger workloads.

Horizontal scaling means adding more servers or machines to distribute the workload. For example, I would choose horizontal scaling when a web application needs to handle more users at the same time.

## **Scaling Scenarios:**

1. A web app that normally handles 1,000 users per day suddenly needs to handle 100,000 after a viral product launch
   Horizontal scaling applies because multiple servers can share the increased user traffic.

2. A data scientist's model training job is running too slowly, and they want a machine with a faster GPU and more RAM.
   Vertical scaling applies because the existing machine needs more powerful hardware resources.

3. A data pipeline that processes 10 files per run now needs to process 10,000 files per run, and the work can be split across machines.
   Horizontal scaling applies because multiple machines can process different files at the same time.

 ### Cloud Concepts Question 3
1. Gmail – SaaS: Gmail is a ready-to-use email application provided over the internet.
2. Azure Virtual Machines – IaaS: It provides virtual machines that users can configure and manage.
3. AWS S3 (Simple Storage Service) – IaaS: It provides cloud storage for storing and retrieving files and objects.
4. GitHub Codespaces – PaaS: It provides a managed cloud development environment where developers can write and test code.
5. Snowflake – SaaS: It provides a managed cloud data platform for storing and analyzing data.
6. Supabase – BaaS: It provides backend services such as databases, authentication, and APIs.

**IaaS (Infrastructure as a Service):- IaaS provides computing infrastructure such as virtual machines, networking, and storage. Azure Virtual Machines is an example. As a developer, I am responsible for managing the operating system, installed software, applications, and data.

**PaaS (Platform as a Service):-
PaaS provides a managed platform for developing and running applications without managing all the underlying infrastructure. GitHub Codespaces is an example because it provides a ready-to-use cloud development environment. As a developer, I am responsible for my code and development environment configuration, while the provider manages the underlying infrastructure.

**SaaS (Software as a Service):-
SaaS provides complete software applications over the internet. Gmail is an example. The provider manages the application, infrastructure, updates, and maintenance, while I am responsible for managing my account and the information I use in the application.

### Cloud Concepts Question 4

A managed data platform like Snowflake or Databricks provides specialized services for storing, processing, and analyzing data. Unlike using AWS or GCP directly, where developers may need to configure and manage different infrastructure services, these platforms provide many data tools in a managed environment.

The main advantage is that developers can focus more on data analysis and less on managing infrastructure. However, they give up some control over the underlying systems and may become dependent on the platform, which can make switching providers more difficult.

### Cloud Concepts Question 5

Cloud computing may not be the best choice when an organization has a stable and predictable workload that runs continuously and can be operated more economically using its own existing hardware. In this situation, owning and maintaining physical servers may be more cost-effective than paying for cloud services.

## Part 2: Cloud Landscape

### Cloud Landscape Question 1

1. **Amazon Web Services (AWS):** AWS offers a wide range of cloud services, including computing, storage, and databases, making it suitable for startups, enterprises, and large organizations.

2. **Microsoft Azure:** Azure provides strong integration with Microsoft products and enterprise systems, making it popular among organizations that already use Microsoft technologies.

3. **Google Cloud Platform (GCP):** GCP is known for its strengths in data analytics, machine learning, and Kubernetes, making it a good choice for technology-focused and data-driven organizations.


### Cloud Landscape Question 2

**Why did the course switch from Azure to Supabase?**

1. Access:- Supabase is easier and faster to set up. Students can create their own accounts without waiting for invitations or permissions like they might need with Azure.

2. Pedagogical fit:- Supabase uses tables with rows and columns, which helps us learn how to store, query, and work with data. These are useful skills for data jobs.

3. Pipeline coherence:- Supabase allows us to store raw and enriched data in two related tables. This makes it easier to check the data and find problems during the project.

### My Reflection:-
When starting a new project, I should choose a cloud tool based on my needs, cost, and ease of use. I should also consider which tool helps me learn and work more efficiently instead of choosing a provider only because it is popular.

### Cloud Landscape Question 3
1. Object storage – AWS S3:** AWS S3 can store a large number of image files and allows us to retrieve them whenever needed.

2. compute – AWS EC2:** AWS EC2 provides virtual machines that can be used for machine learning training with a GPU. I can run the machine for four hours and then shut it down.

3. Serverless compute – AWS Lambda:** AWS Lambda runs code without requiring me to manage servers. It can handle changes in traffic automatically.

4. LLM API – AWS Bedrock:** AWS Bedrock allows applications to send information to large language models and receive text responses.

### Cloud Landscape Question 4
I would create a weather data project that collects weather information from an API, stores it in a database, and generates simple weather summaries.

My technology stack:
1. Weather API: To collect weather information.
2. Supabase: To store weather data in database tables.
3. OpenAI API: To generate summaries of weather information.
Using different providers allows me to choose the best tool for each task. Using only one provider could make billing and management easier. However, I might lose access to useful features from other providers and become dependent on one provider.



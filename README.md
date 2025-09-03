# 💳 Loan Approval Prediction with Machine Learning

This project applies a **Support Vector Machine (SVM)** classifier to predict loan approval status based on applicant details such as gender, education, employment, income, dependents, and property area.  

---

## 📂 Project Structure

├── loan.py # Main script (preprocessing, training, evaluation)
├── loan_data_set.csv # Dataset (loan applications with approval status)
├── requirements.txt # Dependencies
└── README.md # Project documentation

---

## ⚙️ Requirements

Install dependencies using:

```bash
pip install -r requirements.txt

🚀 How to Run

Clone the repository:

git clone https://github.com/omarfoud/loan-approval-prediction.git

cd loan-approval-prediction

Run the script:

python loan.py

Output:

Console prints:

Model accuracy on the test set

🔬 Approach

Data Cleaning:

Removed missing values (dropna).

Converted categorical values to numerical (e.g., Gender, Married, Education, Employment, Property Area).

Mapped Loan_Status to binary (Y=1, N=0).

Replaced "3+" dependents with 4.

Preprocessing:

Dropped Loan_ID column.

Model:

Support Vector Machine (SVM) with linear kernel.

Evaluation:

Accuracy score on test data.

📊 Example Output

Accuracy: 0.80

(Accuracy may vary depending on train-test split.)

📌 Dataset

The dataset (loan_data_set.csv) contains information about loan applications, including:

Gender: Male / Female

Married: Yes / No

Dependents: Number of dependents (0,1,2,3+)

Education: Graduate / Not Graduate

Self_Employed: Yes / No

ApplicantIncome: Income of applicant

CoapplicantIncome: Income of co-applicant

LoanAmount: Loan amount requested

Loan_Amount_Term: Term of loan

Credit_History: Credit history (1 = good, 0 = bad)

Property_Area: Urban / Semiurban / Rural

Loan_Status: Target (Y = Approved, N = Rejected)

🤝 Contribution

Contributions are welcome! Open an issue or submit a pull request to improve the project.


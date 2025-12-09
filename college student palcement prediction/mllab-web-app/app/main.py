from flask import Flask, render_template
import pandas as pd

app = Flask(__name__)

# Load the dataset
df = pd.read_csv('data/CollegePlacement.csv')

@app.route('/')
def index():
    return render_template('index.html')

@app.route('/analysis')
def analysis():
    # Perform data analysis and pass results to the template
    analysis_results = df.describe()  # Example analysis
    return render_template('analysis.html', results=analysis_results)

if __name__ == '__main__':
    app.run(debug=True)
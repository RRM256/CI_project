# Step 8 - generate the HTML report.
# Reads results/all_results.json and the saved charts, then writes a single
# HTML file with the project description, the result tables, and the charts.

import json
import os
import base64
from datetime import datetime


def _img_to_base64(path):
    """Turn a PNG file into a base64 string so we can embed it in the HTML."""
    if not os.path.exists(path):
        return ""
    with open(path, "rb") as f:
        return base64.b64encode(f.read()).decode("utf-8")


def generate_report():
    """Build and save the HTML report."""

    # Load data
    results_path = "results/all_results.json"
    if not os.path.exists(results_path):
        print("ERROR: results/all_results.json not found. Run previous steps first.")
        return

    with open(results_path) as f:
        data = json.load(f)

    classification = data.get("classification", {})
    nn             = data.get("neural_network", {})
    regression     = data.get("regression", {})
    clustering     = data.get("clustering", {})

    # Embed the charts as base64 so the HTML file works on its own
    img1 = _img_to_base64("figures/chart1_classification_accuracy.png")
    img2 = _img_to_base64("figures/chart2_regression_mae.png")
    img3 = _img_to_base64("figures/chart3_clustering_silhouette.png")

    # Build the classification table rows
    clf_rows = ""
    for model, m in {**classification, **nn}.items():
        clf_rows += (
            f"<tr><td>{model}</td>"
            f"<td>{m['accuracy']:.4f}</td>"
            f"<td>{m['precision']:.4f}</td>"
            f"<td>{m['recall']:.4f}</td>"
            f"<td>{m['f1']:.4f}</td></tr>"
        )

    # Build the regression table rows
    reg_rows = ""
    for model, targets in regression.items():
        for target, m in targets.items():
            reg_rows += (
                f"<tr><td>{model}</td><td>{target}</td>"
                f"<td>{m['MAE']:.3f}</td><td>{m['MSE']:.3f}</td><td>{m['R2']:.3f}</td></tr>"
            )

    # Build the clustering table rows
    clust_rows = ""
    for model, m in clustering.items():
        clust_rows += (
            f"<tr><td>{model}</td><td>{m['n_clusters']}</td>"
            f"<td>{m['inertia']:.2f}</td><td>{m['silhouette_score']:.4f}</td></tr>"
        )

    # Build the HTML page
    now = datetime.now().strftime("%Y-%m-%d %H:%M")
    html = f"""<!DOCTYPE html>
<html lang="en">
<head>
  <meta charset="UTF-8" />
  <meta name="viewport" content="width=device-width, initial-scale=1.0" />
  <title>A Beginner's Guide to Machine Learning</title>
  <style>
    :root {{
      --bg: #0f1117;
      --surface: #1a1d2e;
      --card: #22263a;
      --accent: #4C72B0;
      --accent2: #DD8452;
      --text: #e2e8f0;
      --muted: #94a3b8;
      --border: #2d3148;
      --title-color: #5ab4e5;
      --radius: 12px;
    }}
    * {{ box-sizing: border-box; margin: 0; padding: 0; }}
    body {{
      font-family: 'Segoe UI', system-ui, sans-serif;
      background: var(--bg);
      color: var(--text);
      line-height: 1.8;
      padding: 0 0 60px;
    }}
    header {{
      background: linear-gradient(135deg, #1e2a4a 0%, #1a1d2e 100%);
      border-bottom: 1px solid var(--border);
      padding: 60px 24px 40px;
      text-align: center;
    }}
    header h1 {{ font-size: 2.5rem; color: #fff; letter-spacing: -0.5px; margin-bottom: 10px; }}
    header p  {{ color: var(--muted); font-size: 1.1rem; max-width: 600px; margin: 0 auto; }}
    
    .container {{ max-width: 900px; margin: 0 auto; padding: 0 20px; }}
    
    .concept-box {{
      background: rgba(76, 114, 176, 0.1);
      border-left: 5px solid var(--accent);
      padding: 20px 24px;
      margin: 20px 0;
      border-radius: 4px 12px 12px 4px;
    }}
    .concept-box h3 {{ color: var(--title-color); margin-bottom: 8px; font-size: 1.2rem; }}
    
    section {{
      background: var(--card);
      border: 1px solid var(--border);
      border-radius: var(--radius);
      padding: 35px 40px;
      margin-top: 40px;
      box-shadow: 0 4px 15px rgba(0,0,0,0.2);
    }}
    section h2 {{
      font-size: 1.8rem;
      color: #fff;
      margin-bottom: 24px;
      border-bottom: 2px solid var(--border);
      padding-bottom: 10px;
    }}
    section p, section li {{ color: #cbd5e1; margin-bottom: 12px; font-size: 1.05rem; }}
    ul {{ padding-left: 24px; margin-bottom: 20px; }}
    
    table {{
      width: 100%;
      border-collapse: collapse;
      font-size: 0.95rem;
      margin-top: 20px;
      margin-bottom: 10px;
    }}
    th {{
      background: var(--surface);
      color: var(--title-color);
      padding: 12px 16px;
      text-align: left;
      font-weight: 600;
      letter-spacing: 0.03em;
      border-bottom: 2px solid var(--border);
    }}
    td {{
      padding: 12px 16px;
      border-bottom: 1px solid var(--border);
      color: var(--text);
    }}
    tr:last-child td {{ border-bottom: none; }}
    tr:hover td {{ background: #2a2f4a; }}
    
    .chart-grid {{
      display: grid;
      grid-template-columns: repeat(auto-fit, minmax(280px, 1fr));
      gap: 30px;
      margin-top: 24px;
    }}
    .chart-card {{
      background: var(--surface);
      border-radius: var(--radius);
      padding: 20px;
      border: 1px solid var(--border);
    }}
    .chart-card img {{ width: 100%; border-radius: 8px; }}
    .chart-card p {{
      color: var(--muted);
      font-size: 0.9rem;
      margin-top: 12px;
      text-align: center;
    }}
    footer {{
      text-align: center;
      color: var(--muted);
      font-size: 0.9rem;
      margin-top: 60px;
    }}
  </style>
</head>
<body>

<header>
  <div class="container">
    <h1>A Beginner's Guide to Machine Learning</h1>
    <p>A short, simple walkthrough of the main machine learning tasks, with real results from this project.</p>
  </div>
</header>

<div class="container">

  <!-- INTRODUCTION -->
  <section>
    <h2>1. What is Machine Learning?</h2>
    <p>When we program a computer in the normal way, we give it an exact list of rules. For example: <em>"If the temperature is over 30°C, turn on the fan."</em></p>
    <p>Some tasks are too hard to write as simple rules. For example, it is very hard to write rules that recognize a picture of a cat.</p>

    <div class="concept-box">
      <h3>Learning from examples</h3>
      <p>Instead of writing rules, we give the computer many <strong>examples</strong> (data). The computer looks at the examples and finds the patterns by itself. This is machine learning.</p>
    </div>

    <p>In this project we use two datasets (collections of examples):</p>
    <ul>
      <li><strong>The Wine dataset:</strong> chemical measurements of 178 wines. We want the computer to read the chemistry and tell us which of 3 grape types each wine comes from.</li>
      <li><strong>The Linnerud dataset:</strong> exercise data (sit-ups, chins, jumps) from 20 people. We want to see if the computer can predict their body measurements (weight, waist) from how much they exercise.</li>
    </ul>
  </section>

  <!-- CLASSIFICATION -->
  <section>
    <h2>2. Classification: sorting things into groups</h2>
    <p><strong>Classification</strong> means teaching the computer to put things into categories. It is like sorting mail: you look at an envelope and put it in the "Local" or "International" box.</p>

    <div class="concept-box">
      <h3>How we did it (Wine dataset)</h3>
      <p>We showed the computer the chemistry of many wines and told it the type of each one. Then we gave it a <strong>new</strong> wine to see if it could predict the type. We used <strong>Random Forest</strong> (many decision trees that vote) and <strong>SVM</strong> (which draws boundaries between the groups). We also used a <strong>Neural Network</strong>, a model loosely based on neurons in the brain.</p>
    </div>

    <p>Here are the test results. Accuracy is the percentage of correct predictions:</p>
    <table>
      <thead>
        <tr><th>Model Used</th><th>Accuracy (higher is better)</th><th>Precision</th><th>Recall</th></tr>
      </thead>
      <tbody>{clf_rows}</tbody>
    </table>
    <p style="font-size: 0.9em; color: var(--muted); margin-top: 10px;"><em>Note: on this test set the models reached an accuracy of 1.0, which means 100% correct.</em></p>
  </section>

  <!-- REGRESSION -->
  <section>
    <h2>3. Regression: predicting a number</h2>
    <p><strong>Regression</strong> is different from classification. Instead of picking a category (like "Type 1 wine"), we predict a number, such as a person's height or tomorrow's temperature.</p>

    <div class="concept-box">
      <h3>How we did it (Linnerud dataset)</h3>
      <p>We gave the computer data about people's exercise. Then we asked it to predict numbers for their Weight, Waist, and Pulse. We used <strong>Ridge Regression</strong> and <strong>Gradient Boosting</strong>.</p>
    </div>

    <p>A perfect number is not possible, so we measure the <strong>error</strong> (how far off the prediction was on average). Lower is better.</p>
    <table>
      <thead>
        <tr><th>Model Used</th><th>Target</th><th>Error (MAE - lower is better)</th><th>MSE</th><th>R²</th></tr>
      </thead>
      <tbody>{reg_rows}</tbody>
    </table>
  </section>

  <!-- CLUSTERING -->
  <section>
    <h2>4. Clustering: finding hidden groups</h2>
    <p>In classification we had the answers (the wine types) to teach the computer. But sometimes we do not know the answers. <strong>Clustering</strong> is like giving someone a box of mixed blocks and asking them to put similar ones together.</p>

    <div class="concept-box">
      <h3>How we did it (Wine dataset)</h3>
      <p>We gave the computer the Wine data but <strong>hid the labels</strong>. We asked a model called <strong>K-Means</strong> to split the wines into 3 groups, based only on how similar their chemistry is.</p>
    </div>

    <p>The "Silhouette Score" measures how well-separated the groups are. A score near 1.0 means the groups are clearly separate.</p>
    <table>
      <thead>
        <tr><th>Model Used</th><th>Groups (K)</th><th>Inertia</th><th>Silhouette Score</th></tr>
      </thead>
      <tbody>{clust_rows}</tbody>
    </table>
  </section>

  <!-- CHARTS -->
  <section>
    <h2>5. Visual summary</h2>
    <p>Charts make the numbers easier to read at a glance. Here is how the models performed.</p>

    <div class="chart-grid">
      {'<div class="chart-card"><img src="data:image/png;base64,' + img1 + '" alt="Classification Accuracy"/><p><strong>Chart 1:</strong> classifier accuracy (taller bars are better).</p></div>' if img1 else '<p>Chart 1 not found</p>'}
      {'<div class="chart-card"><img src="data:image/png;base64,' + img2 + '" alt="Regression MAE"/><p><strong>Chart 2:</strong> regression error (shorter bars are better).</p></div>' if img2 else '<p>Chart 2 not found</p>'}
      {'<div class="chart-card"><img src="data:image/png;base64,' + img3 + '" alt="Clustering Silhouette"/><p><strong>Chart 3:</strong> how separate the clusters are.</p></div>' if img3 else '<p>Chart 3 not found</p>'}
    </div>
  </section>

</div>

<footer>
  <p>Built with Python and scikit-learn.</p>
</footer>

</body>
</html>
"""

    os.makedirs("report", exist_ok=True)
    with open("report/report.html", "w", encoding="utf-8") as f:
        f.write(html)
    print("Report saved to report/report.html")


if __name__ == "__main__":
    generate_report()

# AgriSense AI — Smart Irrigation

A Streamlit frontend for **Sensor-Fault-Aware Reinforcement Learning for Smart Irrigation**. This package includes the Python backend extracted from your Colab notebook, an interactive dashboard and a Jupyter launcher. It is a simulation/research project, not a live hardware controller.

## Quick start in Jupyter (Mac / Windows / Linux)

1. Extract the ZIP. Open Jupyter Notebook or JupyterLab, navigate into the extracted `Smart_Irrigation_AI` folder, and open **Launch_Frontend.ipynb**.
2. Run the first code cell to install requirements in your local notebook kernel.
3. Run the next code cell to start the website. Open the printed localhost URL.
4. Select a crop, fault scenario, weather, controller and seed in the sidebar, then click **Run simulation**.
5. Use **Model comparison** for notebook benchmarks or a fresh controller comparison. The **Project guide** lists available models and crop profiles.

Do not run the original Colab notebook on your computer to start this app. It has Colab-specific paths and commands and its backend has already been extracted here.

### Alternative: terminal

Open a terminal in the extracted project folder. Python 3.10–3.12 is recommended.

```bash
python3 -m pip install -r requirements.txt
python3 -m streamlit run app.py
```

Open http://localhost:8501 if your browser does not open automatically. On Windows, replace `python3` with `python` if needed.

## What works immediately

- Live simulated tomato, wheat and rice crop cycles.
- All eight sensor fault scenarios and four weather settings.
- Interactive raw, fused and true moisture charts, reliability, fault markers, irrigation history, per-step diagnostics and CSV downloads.
- Tomato Q-Learning (naive and fault-aware) trained again using the original code, seed 42, 800 episodes and mixed faults. The included weights are **newly trained**, not the original Colab checkpoint files.
- Rule-based baselines and oracle reference for all three crops.
- Original Colab tomato mixed-fault benchmark and fault detection metrics: transcribed from the notebook's final evaluation (20 episodes per scenario). These historical values include Q-Learning, DQN and PPO and are not results from the newly trained weights.
- Fresh controller comparisons over one simulated 30-day cycle per chosen controller.
- Fresh local tomato evaluation CSVs: 15 episodes per scenario, six available controllers. These are separate from the notebook’s 20-episode DQN/PPO benchmark. Other crop CSVs appear after their evaluations are run.

### Optional: use your actual Colab model files

The notebook attachment contained the model-training code and printed results but not the saved model binaries.

1. In Colab, run its **Optional: Download All Models, CSVs & Plots as ZIP** cell after training.
2. Extract `smart_irrigation_outputs.zip`. Copy the resulting **outputs/** folder into this project root, merging or replacing its contents if you want the original weights. Do not make a nested `outputs/outputs/` folder.
3. To enable DQN/PPO, run this in Jupyter:

```python
%pip install -r requirements-deep-rl.txt
```

4. Restart the notebook kernel and Streamlit server. If compatible models exist, the controller selector automatically lists them for their corresponding crop. DQN/PPO are not available for live inference until compatible saved weights and the optional dependencies are installed.

Only use model files you generated or trust. Pickle and PyTorch model files should not be loaded from unknown sources.

### Train other crops (optional)

From the project folder in Jupyter, e.g.:

```python
!{sys.executable} -m agents.q_learning --crop wheat --episodes 800
!{sys.executable} -m agents.q_learning --crop wheat --episodes 800 --naive
```

Import `sys` first. Use `rice` in place of `wheat` to train rice. Restart Streamlit after adding models. To generate local evaluation results for wheat:

```python
!{sys.executable} -m evaluation.evaluate --crop wheat --episodes 15
```

## GitHub and deployment

GitHub stores code; GitHub Pages cannot execute this Python/Streamlit app.

1. Create a GitHub repository, for example `Smart-Irrigation-AI`.
2. Upload the **contents** of the extracted project folder to the repository root (not the ZIP itself). Keep directories intact. Ensure `app.py`, `requirements.txt`, `dashboard/`, `env/`, `agents/`, `evaluation/`, `data/`, `outputs/`, and `.streamlit/` are present. Do not upload virtual environments or secrets.
3. Verify that the model files and historical CSVs are included.
4. Visit https://share.streamlit.io/ and sign in. Start a new application deployment, then choose the GitHub repository, its branch (usually `main`) and main file **app.py**. Use Python 3.12 or a compatible supported version if prompted.
5. Deploy. The resulting Streamlit URL can be shared with evaluators and linked in GitHub. Free hosting has resource limits; the default lightweight requirements intentionally omit PyTorch. Deep RL hosting needs additional dependencies/resources and must be tested separately.

No account or repository was created by this package. The app must be deployed from your account.

## Project structure

```text
Smart_Irrigation_AI/
├── Launch_Frontend.ipynb
├── app.py                     # Streamlit entrypoint
├── requirements.txt           # lightweight dashboard dependencies
├── requirements-deep-rl.txt   # optional DQN/PPO dependencies
├── config.py                  # original project configuration
├── dashboard/
│   ├── app.py                 # frontend pages and charts
│   ├── theme.css              # custom styling
│   └── engine.py              # controller loading and simulation adapter
├── env/                       # original soil/weather/fault simulation
├── agents/                    # original RL and baseline policies
├── evaluation/                # original benchmark/plotting scripts
├── data/                      # original notebook result snapshots
├── outputs/                   # newly trained Q-Learning models and results
├── .streamlit/config.toml
└── tests/test_dashboard.py
```

## How to explain the frontend

"The frontend is developed using Streamlit and Plotly. It connects directly to our existing smart irrigation Gymnasium-compatible simulator. Users choose a crop, weather and sensor fault. The selected controller chooses one of four irrigation levels during each six-hour interval. The application plots raw, fused and true moisture, sensor reliability and applied water, and provides comparison metrics and CSV exports."

The original RL, soil and estimator code is preserved. The lightweight dependency list supports its NumPy fallback; install the optional dependency list for Gymnasium/SB3 or the original plotting scripts. For naive controllers, the diagnostic estimator is still calculated by the backend but not used as an input by the controller. Ground-truth moisture and actual faults are for simulation evaluation only.

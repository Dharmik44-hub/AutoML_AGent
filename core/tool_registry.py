from tools.assign_model_tool import assign_model_tool_logic
from tools.automl_tool import automl_tool
from tools.compare_model_tool import compare_models_tool
from tools.create_model_tool import create_model_tool
from tools.data_analysis_tool import (
    correlation_analysis_tool_logic,
    descriptive_statistics_tool_logic,
    missing_values_tool_logic,
)
from tools.eda_plot_tool import eda_plot_tool_logic
from tools.ensemble_model_tool import ensemble_model_tool
from tools.finalize_model_tool import finalize_model_tool
from tools.leaderboard_tool import leaderboard_tool
from tools.load_dataset_tool import load_dataset_tool
from tools.load_model_tool import load_model_tool
from tools.plot_tool import plot_model_tool
from tools.save_model_tool import save_model_tool
from tools.setup_tool import setup_tool
from tools.show_data_tool import show_data_tool_logic
from tools.show_model_tool import show_model_tool
from tools.tune_model_tool import tune_model_tool

# Grouped by pipeline stage for readability.
TOOL_REGISTRY = {
    # --- Data ingestion ---
    "load_dataset_tool":            load_dataset_tool,

    # --- Data exploration ---
    "show_data_tool":               show_data_tool_logic,
    "descriptive_statistics_tool":  descriptive_statistics_tool_logic,
    "missing_values_tool":          missing_values_tool_logic,
    "correlation_analysis_tool":    correlation_analysis_tool_logic,
    "eda_plot_tool":                eda_plot_tool_logic,

    # --- Experiment setup ---
    "setup_tool":                   setup_tool,

    # --- Model training ---
    "compare_models_tool":          compare_models_tool,
    "create_model_tool":            create_model_tool,
    "tune_model_tool":              tune_model_tool,
    "ensemble_model_tool":          ensemble_model_tool,
    "automl_tool":                  automl_tool,

    # --- Model evaluation & inspection ---
    "leaderboard_tool":             leaderboard_tool,
    "plot_model_tool":              plot_model_tool,
    "show_model_tool":              show_model_tool,

    # --- Model management ---
    "assign_model_tool":            assign_model_tool_logic,
    "finalize_model_tool":          finalize_model_tool,
    "save_model_tool":              save_model_tool,
    "load_model_tool":              load_model_tool,
}

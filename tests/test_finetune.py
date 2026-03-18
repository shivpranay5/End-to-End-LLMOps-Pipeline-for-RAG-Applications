# tests/test_finetune.py
import pytest
from unittest.mock import patch, MagicMock, mock_open
import json
import os
import sys

# Add scripts directory to path
sys.path.append(os.path.abspath("scripts"))

@pytest.fixture
def mock_dataset():
    with patch("scripts.finetune_model.load_dataset") as mock_load:
        # Create mock train and eval datasets
        mock_train_dataset = MagicMock()
        mock_train_dataset.map.return_value = mock_train_dataset
        
        mock_eval_dataset = MagicMock()
        mock_eval_dataset.map.return_value = mock_eval_dataset
        
        # Create the main dataset with train_test_split method
        mock_main_dataset = MagicMock()
        mock_main_dataset.train_test_split.return_value = {
            "train": mock_train_dataset,
            "test": mock_eval_dataset
        }
        
        mock_load.return_value = mock_main_dataset
        
        yield mock_train_dataset, mock_eval_dataset

def test_finetune(mock_dataset):
    mock_train_dataset, mock_eval_dataset = mock_dataset
    
    with patch("scripts.finetune_model.AutoModelForCausalLM") as mock_model_class, \
         patch("scripts.finetune_model.AutoTokenizer") as mock_tokenizer_class, \
         patch("scripts.finetune_model.Trainer") as mock_trainer_class, \
         patch("scripts.finetune_model.TrainingArguments"), \
         patch("scripts.finetune_model.DataCollatorForLanguageModeling"), \
         patch("comet_ml.Experiment") as mock_experiment:
        
        # Mock tokenizer
        mock_tokenizer = MagicMock()
        mock_tokenizer.pad_token = None
        mock_tokenizer.eos_token = "<EOS>"
        mock_tokenizer_class.from_pretrained.return_value = mock_tokenizer
        
        # Mock model
        mock_model = MagicMock()
        mock_model_class.from_pretrained.return_value = mock_model
        
        # Mock trainer instance
        mock_trainer = MagicMock()
        mock_trainer.evaluate.return_value = {"eval_loss": 2.8, "eval_runtime": 32.18}
        mock_trainer_class.return_value = mock_trainer
        
        # Mock experiment
        mock_exp = MagicMock()
        mock_experiment.return_value = mock_exp
        
        with patch("builtins.open", mock_open()):
            from scripts.finetune_model import finetune
            finetune()
        
        # Verify training was called
        mock_trainer.train.assert_called_once()
        
        # Verify model was saved
        mock_trainer.save_model.assert_called_once_with("data/models/finetuned")
        
        # Verify tokenizer was saved
        mock_tokenizer.save_pretrained.assert_called_once_with("data/models/finetuned")
        
        # Verify evaluation was called
        mock_trainer.evaluate.assert_called_once()
        
        # Verify metrics were logged to Comet
        mock_exp.log_metrics.assert_called_once()
        
        # Verify experiment ended
        mock_exp.end.assert_called_once()
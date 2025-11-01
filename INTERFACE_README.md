# 🚗 Mountain Car DQN - Professional Web Interface

A professional, interactive web interface for training and testing Deep Q-Network (DQN) agents on the OpenAI Gym Mountain Car environment.

![Mountain Car](https://gymnasium.farama.org/_images/mountain_car.gif)

## ✨ Features

### 🎯 **Training Dashboard**
- **Interactive Configuration**: Adjust hyperparameters with intuitive sliders and inputs
- **Real-time Monitoring**: Watch training metrics update live
- **Live Visualizations**: Dynamic charts showing rewards, epsilon decay, and performance
- **Auto-saving**: Automatically saves successful models during training
- **Progress Tracking**: Visual progress bar and episode-by-episode status

### 🧪 **Testing Suite**
- **Model Selection**: Easy dropdown to choose from trained models
- **Batch Testing**: Run multiple test episodes at once
- **Performance Metrics**: View success rate, average steps, and rewards
- **Detailed Results**: Tabular view of each test episode

### 📊 **Analytics Dashboard**
- **Comprehensive Visualizations**: 6 different charts analyzing training performance
- **Moving Averages**: Smooth success rate trends
- **Statistical Summary**: Key metrics and training statistics
- **Export-ready**: Professional charts for presentations

### ℹ️ **Information Hub**
- **Problem Description**: Understand the Mountain Car challenge
- **Algorithm Details**: Learn about DQN and its components
- **Quick Start Guide**: Step-by-step instructions
- **Best Practices**: Tips for optimal training

## 🚀 Quick Start

### Prerequisites
- Python 3.8 or higher
- pip (Python package manager)

### Installation

1. **Clone the repository** (if you haven't already):
```bash
git clone https://github.com/pylSER/Deep-Reinforcement-learning-Mountain-Car.git
cd Deep-Reinforcement-learning-Mountain-Car
```

2. **Install dependencies**:
```bash
pip install -r requirements.txt
```

### Running the Interface

Start the Streamlit app:
```bash
streamlit run app.py
```

The interface will automatically open in your default web browser at `http://localhost:8501`

## 📖 User Guide

### Training a Model

1. **Navigate to the "Train Model" tab**
2. **Configure hyperparameters**:
   - **Episodes**: Number of training episodes (default: 400)
   - **Learning Rate**: Neural network learning rate (default: 0.001)
   - **Epsilon Decay**: Exploration decay rate (default: 0.05)
   - **Batch Size**: Replay buffer sample size (default: 32)
   - **Minimum Epsilon**: Minimum exploration rate (default: 0.01)
   - **Max Iterations**: Maximum steps per episode (default: 201)

3. **Click "🚀 Start Training"**
4. **Monitor progress** in real-time:
   - Progress bar shows training completion
   - Metrics display current episode statistics
   - Charts update every 5 episodes
   - Success/failure status for each episode

5. **Training completes automatically** and saves the final model

### Testing a Model

1. **Navigate to the "Test Model" tab**
2. **Select a trained model** from the dropdown
3. **Choose number of test episodes** (1-50)
4. **Click "🧪 Run Test"**
5. **View results**:
   - Success rate across all episodes
   - Average steps to completion
   - Average reward earned
   - Detailed table of each episode

### Analyzing Results

1. **Navigate to the "Analytics" tab** (after training)
2. **View comprehensive visualizations**:
   - Episode rewards over time
   - Epsilon decay curve
   - Maximum positions reached
   - Iterations per episode
   - Success rate (moving average)
   - Cumulative successes
3. **Review training statistics** at the bottom

## 🎨 Interface Screenshots

### Training Dashboard
- Clean, professional layout
- Real-time metrics and charts
- Progress tracking
- Status updates

### Testing Interface
- Model selection dropdown
- Test configuration
- Results table
- Performance metrics

### Analytics Dashboard
- 6 comprehensive charts
- Statistical summaries
- Professional visualizations

## 📁 Project Structure

```
Deep-Reinforcement-learning-Mountain-Car/
├── app.py                      # Main Streamlit interface
├── mountain_car_trainer.py     # Enhanced training class with callbacks
├── MountainCarV2.py           # Original training script
├── testMountainCar.py         # Original testing script
├── requirements.txt           # Python dependencies
├── README.md                  # Original README
├── INTERFACE_README.md        # This file
├── models/                    # Trained models directory (created automatically)
│   ├── mountain_car_model.h5
│   ├── checkpoint_ep50.h5
│   └── ...
└── trainedModel/             # Original trained models
```

## 🔧 Configuration Options

### Training Hyperparameters

| Parameter | Default | Range | Description |
|-----------|---------|-------|-------------|
| Episodes | 400 | 50-1000 | Number of training episodes |
| Learning Rate | 0.001 | 0.0001-0.01 | Adam optimizer learning rate |
| Epsilon Decay | 0.05 | 0.01-0.1 | Exploration rate decay per episode |
| Batch Size | 32 | 16-128 | Replay buffer sampling size |
| Epsilon Min | 0.01 | 0.001-0.05 | Minimum exploration rate |
| Max Iterations | 201 | 50-500 | Maximum steps per episode |

### Recommended Settings

**Fast Training** (for testing):
- Episodes: 100
- Epsilon Decay: 0.1
- Learning Rate: 0.005

**Optimal Performance**:
- Episodes: 400
- Epsilon Decay: 0.05
- Learning Rate: 0.001

**Thorough Training**:
- Episodes: 600
- Epsilon Decay: 0.03
- Learning Rate: 0.001

## 🎓 Understanding the Metrics

### Reward
- **Negative values**: Agent hasn't reached goal
- **Higher is better**: More efficient path
- **Typical range**: -200 to -80 (early), -80 to 0 (late)

### Epsilon
- **Starts at 1.0**: 100% exploration
- **Decreases over time**: More exploitation
- **Minimum value**: Maintains some exploration

### Max Position
- **Goal**: Reach 0.5 (flag position)
- **Range**: -1.2 to 0.6
- **Tracks**: Best position reached in episode

### Success Rate
- **Successful episode**: Reaches goal (position ≥ 0.5)
- **Failed episode**: Doesn't reach goal in 200 steps
- **Typical convergence**: 70-100% after 300+ episodes

## 🐛 Troubleshooting

### Interface won't start
```bash
# Ensure all dependencies are installed
pip install -r requirements.txt --upgrade

# Check Streamlit installation
streamlit --version

# Try running with explicit Python
python -m streamlit run app.py
```

### Training errors
- **Memory issues**: Reduce batch size or episodes
- **GPU errors**: Ensure TensorFlow GPU support is configured
- **Slow training**: Consider using GPU acceleration

### Model loading issues
- Ensure models are in the `./models/` directory
- Check model file format (.h5 extension)
- Verify model was saved completely

## 🚀 Performance Tips

1. **Use GPU acceleration** for faster training (optional)
2. **Start with default hyperparameters** before experimenting
3. **Train for at least 300 episodes** for convergence
4. **Monitor epsilon decay** - should reach min around episode 200
5. **Save checkpoints** every 50 episodes for comparison

## 📊 Expected Results

### Training Timeline
- **Episodes 1-50**: Random exploration, low success rate
- **Episodes 50-150**: Learning begins, occasional successes
- **Episodes 150-300**: Rapid improvement, increasing success rate
- **Episodes 300+**: Consistent success, optimizing performance

### Typical Performance
- **Success Rate**: 80-100% (after convergence)
- **Average Steps**: 90-120 (successful episodes)
- **Training Time**: 4-6 minutes (CPU), 2-3 minutes (GPU)

## 🤝 Original Project

This interface is built on top of the excellent work by [@pylSER](https://github.com/pylSER):
- Original Repository: [Deep-Reinforcement-learning-Mountain-Car](https://github.com/pylSER/Deep-Reinforcement-learning-Mountain-Car)

## 📝 Technical Stack

- **Frontend**: Streamlit
- **Visualization**: Plotly
- **Deep Learning**: Keras + TensorFlow
- **RL Environment**: OpenAI Gym
- **Data Processing**: NumPy, Pandas

## 🎯 Next Steps

1. **Train your first model** with default settings
2. **Experiment with hyperparameters** to improve performance
3. **Compare different models** using the analytics dashboard
4. **Test models** to validate training results

## 📧 Support

If you encounter any issues or have questions:
1. Check the troubleshooting section above
2. Review the Information tab in the interface
3. Consult the original repository's documentation

---

**Happy Training! 🚗💨**

Built with ❤️ using Streamlit | OpenAI Gym | Keras

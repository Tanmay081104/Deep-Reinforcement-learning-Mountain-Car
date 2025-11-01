import streamlit as st
import gymnasium as gym
import numpy as np
import pandas as pd
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from keras import models
import os
import time
from mountain_car_trainer import MountainCarTrainer
import base64
from io import BytesIO
from PIL import Image

# Page config
st.set_page_config(
    page_title="Mountain Car DQN Trainer",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    .main-header {
        font-size: 3rem;
        font-weight: bold;
        color: #1f77b4;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #1f77b4;
    }
    .success-message {
        background-color: #d4edda;
        color: #155724;
        padding: 1rem;
        border-radius: 0.5rem;
        border-left: 4px solid #28a745;
    }
    .stButton>button {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state
if 'training_active' not in st.session_state:
    st.session_state.training_active = False
if 'training_history' not in st.session_state:
    st.session_state.training_history = None
if 'trainer' not in st.session_state:
    st.session_state.trainer = None

# Title
st.markdown('<h1 class="main-header">🚗 Mountain Car DQN Trainer</h1>', unsafe_allow_html=True)
st.markdown("### Deep Reinforcement Learning with OpenAI Gym")

# Sidebar
with st.sidebar:
    st.image("https://gymnasium.farama.org/_images/mountain_car.gif", use_column_width=True)
    st.markdown("---")
    st.markdown("### About")
    st.info(
        "**Mountain Car** is a classic reinforcement learning problem where "
        "an underpowered car must learn to build momentum to reach the goal on top of a hill."
    )
    st.markdown("**Algorithm:** Deep Q-Network (DQN)")
    st.markdown("**Framework:** Keras + OpenAI Gym")

# Main tabs
tab1, tab2, tab3, tab4 = st.tabs(["🎯 Train Model", "🧪 Test Model", "📊 Analytics", "ℹ️ Info"])

# Training Tab
with tab1:
    st.header("Training Configuration")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("Hyperparameters")
        episodes = st.slider("Number of Episodes", 50, 1000, 400, 50)
        learning_rate = st.select_slider(
            "Learning Rate",
            options=[0.0001, 0.0005, 0.001, 0.005, 0.01],
            value=0.001
        )
        epsilon_decay = st.slider("Epsilon Decay", 0.01, 0.1, 0.05, 0.01)
        batch_size = st.selectbox("Batch Size", [16, 32, 64, 128], index=1)
    
    with col2:
        st.subheader("Training Options")
        epsilon_min = st.slider("Minimum Epsilon", 0.001, 0.05, 0.01, 0.001)
        max_iterations = st.number_input("Max Iterations per Episode", 50, 500, 201, 10)
        save_every = st.number_input("Save Model Every N Episodes", 10, 100, 50, 10)
        model_name = st.text_input("Model Save Name", "mountain_car_model.h5")
    
    st.markdown("---")
    
    # Training controls
    col1, col2, col3 = st.columns([1, 1, 2])
    
    with col1:
        if st.button("🚀 Start Training", type="primary", disabled=st.session_state.training_active):
            st.session_state.training_active = True
            st.rerun()
    
    with col2:
        if st.button("⏹️ Stop Training", disabled=not st.session_state.training_active):
            st.session_state.training_active = False
            st.rerun()
    
    # Training execution
    if st.session_state.training_active:
        st.markdown("---")
        st.subheader("Training Progress")
        
        # Create progress containers
        progress_bar = st.progress(0)
        status_text = st.empty()
        
        # Metrics columns
        metric_col1, metric_col2, metric_col3, metric_col4 = st.columns(4)
        
        with metric_col1:
            episode_metric = st.empty()
        with metric_col2:
            reward_metric = st.empty()
        with metric_col3:
            epsilon_metric = st.empty()
        with metric_col4:
            success_metric = st.empty()
        
        # Chart placeholders
        chart_placeholder = st.empty()
        
        # Initialize environment and trainer
        env = gym.make('MountainCar-v0')
        config = {
            'episodes': episodes,
            'learning_rate': learning_rate,
            'epsilon_decay': epsilon_decay,
            'epsilon_min': epsilon_min,
            'max_iterations': max_iterations,
            'batch_size': batch_size
        }
        
        trainer = MountainCarTrainer(env, config)
        st.session_state.trainer = trainer
        
        # Training data for real-time plotting
        training_data = {
            'episodes': [],
            'rewards': [],
            'epsilon': [],
            'max_positions': [],
            'success_count': 0
        }
        
        # Episode callback
        def on_episode_end(episode, metrics):
            training_data['episodes'].append(episode)
            training_data['rewards'].append(metrics['reward'])
            training_data['epsilon'].append(metrics['epsilon'])
            training_data['max_positions'].append(metrics['max_position'])
            
            if metrics['success']:
                training_data['success_count'] += 1
            
            # Update progress
            progress = (episode + 1) / episodes
            progress_bar.progress(progress)
            status_text.text(f"Episode {episode + 1}/{episodes} - " + 
                           ("✅ Success" if metrics['success'] else "❌ Failed"))
            
            # Update metrics
            episode_metric.metric("Current Episode", f"{episode + 1}/{episodes}")
            reward_metric.metric("Latest Reward", f"{metrics['reward']:.2f}")
            epsilon_metric.metric("Epsilon", f"{metrics['epsilon']:.3f}")
            success_metric.metric("Success Rate", 
                                f"{training_data['success_count']}/{episode + 1}")
            
            # Update chart every 5 episodes
            if episode % 5 == 0:
                fig = make_subplots(
                    rows=2, cols=2,
                    subplot_titles=('Rewards', 'Epsilon Decay', 'Max Position', 'Success Rate'),
                    specs=[[{"secondary_y": False}, {"secondary_y": False}],
                           [{"secondary_y": False}, {"secondary_y": False}]]
                )
                
                # Rewards
                fig.add_trace(
                    go.Scatter(x=training_data['episodes'], y=training_data['rewards'],
                             mode='lines', name='Reward', line=dict(color='blue')),
                    row=1, col=1
                )
                
                # Epsilon
                fig.add_trace(
                    go.Scatter(x=training_data['episodes'], y=training_data['epsilon'],
                             mode='lines', name='Epsilon', line=dict(color='red')),
                    row=1, col=2
                )
                
                # Max Position
                fig.add_trace(
                    go.Scatter(x=training_data['episodes'], y=training_data['max_positions'],
                             mode='lines', name='Max Position', line=dict(color='green')),
                    row=2, col=1
                )
                
                # Success Rate
                success_rate = [training_data['success_count'] / (i + 1) * 100 
                              for i in range(len(training_data['episodes']))]
                fig.add_trace(
                    go.Scatter(x=training_data['episodes'], y=success_rate,
                             mode='lines', name='Success %', line=dict(color='purple')),
                    row=2, col=2
                )
                
                fig.update_layout(height=600, showlegend=False)
                chart_placeholder.plotly_chart(fig, use_column_width=True)
            
            # Save model periodically
            if (episode + 1) % save_every == 0:
                model_path = f'./models/checkpoint_ep{episode + 1}.h5'
                trainer.save_model(model_path)
        
        trainer.on_episode_end = on_episode_end
        
        # Run training
        try:
            history = trainer.train()
            st.session_state.training_history = history
            
            # Save final model
            final_model_path = f'./models/{model_name}'
            trainer.save_model(final_model_path)
            
            st.success(f"✅ Training completed! Model saved to {final_model_path}")
            st.session_state.training_active = False
            
        except Exception as e:
            st.error(f"❌ Training error: {str(e)}")
            st.session_state.training_active = False
        
        finally:
            env.close()

# Testing Tab
with tab2:
    st.header("Test Trained Model")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        # Model selection
        models_dir = './models'
        if os.path.exists(models_dir):
            model_files = [f for f in os.listdir(models_dir) if f.endswith('.h5')]
            if model_files:
                selected_model = st.selectbox("Select Model", model_files)
            else:
                selected_model = None
                st.warning("⚠️ No trained models found. Please train a model first.")
        else:
            selected_model = None
            st.warning("⚠️ Models directory not found. Please train a model first.")
    
    with col2:
        num_episodes = st.number_input("Number of Test Episodes", 1, 50, 5)
    
    if selected_model and st.button("🧪 Run Test", type="primary"):
        st.markdown("---")
        
        try:
            # Load model
            model_path = os.path.join(models_dir, selected_model)
            model = models.load_model(model_path)
            
            st.info(f"📦 Loaded model: {selected_model}")
            
            # Test environment
            env = gym.make('MountainCar-v0')
            
            # Results container
            test_results = []
            
            progress_bar = st.progress(0)
            results_container = st.empty()
            
            for episode in range(num_episodes):
                state, _ = env.reset()
                currentState = state.reshape(1, 2)
                rewardSum = 0
                
                for t in range(200):
                    action = np.argmax(model.predict(currentState, verbose=0)[0])
                    new_state, reward, terminated, truncated, info = env.step(action)
                    done = terminated or truncated
                    new_state = new_state.reshape(1, 2)
                    currentState = new_state
                    rewardSum += reward
                    
                    if done:
                        test_results.append({
                            'Episode': episode + 1,
                            'Steps': t + 1,
                            'Total Reward': rewardSum,
                            'Status': '✅ Success'
                        })
                        break
                else:
                    test_results.append({
                        'Episode': episode + 1,
                        'Steps': 200,
                        'Total Reward': rewardSum,
                        'Status': '❌ Failed'
                    })
                
                progress_bar.progress((episode + 1) / num_episodes)
            
            env.close()
            
            # Display results
            st.markdown("### Test Results")
            df = pd.DataFrame(test_results)
            st.dataframe(df)
            
            # Summary metrics
            col1, col2, col3 = st.columns(3)
            with col1:
                success_count = len([r for r in test_results if 'Success' in r['Status']])
                st.metric("Success Rate", f"{success_count}/{num_episodes}")
            with col2:
                avg_steps = np.mean([r['Steps'] for r in test_results])
                st.metric("Avg Steps", f"{avg_steps:.1f}")
            with col3:
                avg_reward = np.mean([r['Total Reward'] for r in test_results])
                st.metric("Avg Reward", f"{avg_reward:.2f}")
            
            st.success("✅ Testing completed!")
            
        except Exception as e:
            st.error(f"❌ Testing error: {str(e)}")

# Analytics Tab
with tab3:
    st.header("Training Analytics")
    
    if st.session_state.training_history is not None:
        history = st.session_state.training_history
        
        # Create comprehensive visualization
        fig = make_subplots(
            rows=3, cols=2,
            subplot_titles=('Episode Rewards', 'Epsilon Decay', 
                          'Max Positions', 'Iterations per Episode',
                          'Success Rate (Moving Avg)', 'Cumulative Success'),
            specs=[[{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}],
                   [{"secondary_y": False}, {"secondary_y": False}]]
        )
        
        episodes = history['episodes']
        
        # Rewards
        fig.add_trace(
            go.Scatter(x=episodes, y=history['rewards'], mode='lines+markers',
                     name='Reward', line=dict(color='blue', width=2)),
            row=1, col=1
        )
        
        # Epsilon
        fig.add_trace(
            go.Scatter(x=episodes, y=history['epsilon'], mode='lines',
                     name='Epsilon', line=dict(color='red', width=2)),
            row=1, col=2
        )
        
        # Max Positions
        fig.add_trace(
            go.Scatter(x=episodes, y=history['max_positions'], mode='lines+markers',
                     name='Max Position', line=dict(color='green', width=2)),
            row=2, col=1
        )
        
        # Iterations
        fig.add_trace(
            go.Scatter(x=episodes, y=history['iterations'], mode='lines+markers',
                     name='Iterations', line=dict(color='orange', width=2)),
            row=2, col=2
        )
        
        # Success rate (moving average)
        window_size = 20
        success_binary = [1 if s else 0 for s in history['success']]
        if len(success_binary) >= window_size:
            moving_avg = pd.Series(success_binary).rolling(window=window_size).mean() * 100
            fig.add_trace(
                go.Scatter(x=episodes, y=moving_avg, mode='lines',
                         name='Success Rate', line=dict(color='purple', width=2)),
                row=3, col=1
            )
        
        # Cumulative success
        cumulative_success = np.cumsum(success_binary)
        fig.add_trace(
            go.Scatter(x=episodes, y=cumulative_success, mode='lines',
                     name='Cumulative Success', line=dict(color='teal', width=2)),
            row=3, col=2
        )
        
        fig.update_layout(height=1000, showlegend=False)
        st.plotly_chart(fig, use_column_width=True)
        
        # Statistics
        st.markdown("---")
        st.subheader("Training Statistics")
        
        col1, col2, col3, col4 = st.columns(4)
        with col1:
            st.metric("Total Episodes", len(episodes))
        with col2:
            total_success = sum(success_binary)
            st.metric("Total Successes", total_success)
        with col3:
            success_rate = (total_success / len(episodes)) * 100 if episodes else 0
            st.metric("Overall Success Rate", f"{success_rate:.1f}%")
        with col4:
            avg_reward = np.mean(history['rewards'])
            st.metric("Average Reward", f"{avg_reward:.2f}")
        
    else:
        st.info("📊 No training data available. Please train a model first.")

# Info Tab
with tab4:
    st.header("About Mountain Car DQN")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("📖 Problem Description")
        st.markdown("""
        **Mountain Car** is a classic reinforcement learning environment where:
        - A car is positioned between two mountains
        - The goal is to reach the flag on top of the right mountain
        - The car's engine is not strong enough to climb in a single pass
        - The agent must learn to build momentum by moving back and forth
        
        **State Space:**
        - Position: [-1.2, 0.6]
        - Velocity: [-0.07, 0.07]
        
        **Action Space:**
        - 0: Push left
        - 1: No push
        - 2: Push right
        """)
        
        st.subheader("🎯 Goal")
        st.markdown("""
        Reach position ≥ 0.5 (the flag) in as few steps as possible.
        """)
    
    with col2:
        st.subheader("🧠 DQN Algorithm")
        st.markdown("""
        **Deep Q-Network** uses:
        - **Neural Network**: Approximates Q-values
        - **Experience Replay**: Stores and samples past experiences
        - **Target Network**: Stabilizes training
        - **Epsilon-Greedy**: Balances exploration vs exploitation
        
        **Network Architecture:**
        ```
        Input Layer: 2 neurons (position, velocity)
        Hidden Layer 1: 24 neurons (ReLU)
        Hidden Layer 2: 48 neurons (ReLU)
        Output Layer: 3 neurons (Q-values for each action)
        ```
        
        **Hyperparameters:**
        - Gamma (discount factor): 0.99
        - Batch size: 32
        - Replay buffer: 20,000 experiences
        - Optimizer: Adam
        """)
    
    st.markdown("---")
    st.subheader("🚀 Quick Start Guide")
    
    st.markdown("""
    1. **Train a Model**: Go to the "Train Model" tab and configure hyperparameters
    2. **Monitor Progress**: Watch real-time training metrics and charts
    3. **Test Performance**: Use the "Test Model" tab to evaluate trained models
    4. **Analyze Results**: View detailed analytics in the "Analytics" tab
    
    **Tips for Better Performance:**
    - Start with default hyperparameters
    - Train for at least 300-400 episodes
    - Lower epsilon decay for more exploration
    - Increase batch size for more stable learning
    """)
    
    st.markdown("---")
    st.info("💡 **Note**: Training typically converges after ~300 episodes. The model learns to reach the goal in under 200 steps.")

# Footer
st.markdown("---")
st.markdown(
    '<div style="text-align: center; color: #888;">Built with ❤️ using Streamlit | '
    'OpenAI Gym | Keras</div>',
    unsafe_allow_html=True
)

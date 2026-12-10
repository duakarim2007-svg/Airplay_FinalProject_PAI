# AirPlay: Webcam Hand-Gesture Controlled Games

A set of four games played with your hand in front of a webcam. No keyboard or mouse is needed. The program tracks the hand with MediaPipe, recognizes gestures with a machine learning model trained on our own dataset, and turns them into game controls.

Course project for **Programming for AI**, FAST NUCES Karachi (Section BAI-2B).

**Author:** Dua [add last name], 25K-0152 [add teammates if any]

## Games

| Game | Controls | Extra features |
|---|---|---|
| Space Shooter | Hand position moves the ship, fist = shoot, palm = shield | Power-ups: triple shot, extra life |
| Car Racing | Move hand left/right to steer, fist = brake, palm = boost | Near-miss bonus |
| Flappy Bird | Hand height controls the bird, palm = slow motion | Coins in the gaps |
| Fruit Ninja | Index fingertip is the blade, palm = slow motion | Multi-slice combo bonus |

Other features: menu selected by pointing at a game and holding still, high scores saved to `highscores.json`, sound effects, and automatic pause when the hand leaves the camera view.

Gestures used: **palm**, **fist**, **point** (index finger up), **peace** (two fingers). Peace restarts a game and holding point returns to the menu.

## How it works

1. MediaPipe Hands finds 21 landmark points on the hand in every webcam frame.
2. The landmark coordinates are made relative to the wrist and scaled, giving 42 features that do not depend on hand size or position.
3. A Random Forest classifier (best of three models we compared) predicts the gesture.
4. The last 5 predictions are combined by majority vote to avoid flickering.
5. The gesture and hand position control the game.

## Project files

| File | Purpose |
|---|---|
| `hand_test.py` | First test: webcam with hand landmarks drawn |
| `collect_data.py` | Records labelled landmark samples into `gestures.csv` |
| `train_model.py` | Trains KNN, Random Forest and MLP, saves the best model and the confusion matrix |
| `airplay.py` | Main program with the menu and all four games |
| `gestures.csv` | Our dataset |
| `gesture_model.pkl` | Trained model used by the games |
| `confusion_matrix.png` | Confusion matrix of the best model |
| `requirements.txt` | Python libraries needed |

## Setup

You need Python **3.9 to 3.12** (MediaPipe 0.10.14 does not work with Python 3.13 or newer) and a laptop with a webcam.

```
pip install -r requirements.txt
```

On Windows with several Python versions installed, use `py -3.12` before every command, for example `py -3.12 -m pip install -r requirements.txt`.

## Run

Play the games (uses the included trained model):

```
python airplay.py
```

Stand about an arm's length from the camera with good lighting and keep your whole hand visible. Press **Esc** to go back to the menu, and Esc on the menu to quit.

### Record your own data and retrain (optional)

```
python collect_data.py
python train_model.py
```

In `collect_data.py` press 1 (palm), 2 (fist), 3 (point) or 4 (peace) to record that gesture, space to stop, and q to finish. New samples are added to `gestures.csv`. Then `train_model.py` trains the models again and saves a new `gesture_model.pkl`.

## Dataset

- **File:** `gestures.csv`
- **Source:** collected by us with `collect_data.py` using a laptop webcam (self-collected). Hand landmarks were extracted with MediaPipe Hands.
- **Size:** 1636 samples: palm 424, peace 409, point 402, fist 401
- **Columns:** `label` plus 42 numeric columns `x0, y0, ... x20, y20` (normalized landmark coordinates)
- **Collected by:** [who recorded the data, date, lighting and distance]
- No images or video are stored, only landmark numbers.

## Results

Test set of 328 samples (80/20 stratified split):

| Model | Accuracy |
|---|---|
| KNN (k = 5) | 99.09 % |
| Random Forest (100 trees) | 99.70 % |
| MLP (64, 32) | 99.09 % |

The Random Forest was used in the games. Only one fist sample was predicted as point. The test samples come from the same recordings as the training samples, so accuracy for a new person or a new room is likely lower.

Real-time speed: [your FPS] frames per second on [your laptop].

## Limitations

- One hand and one player at a time
- Only four gestures
- Works best in good lighting with the hand clearly visible
- Data recorded by [one person / few people], so other users may see lower accuracy

## References

- F. Zhang et al., "MediaPipe Hands: On-device Real-time Hand Tracking," arXiv:2006.10214, 2020.
- F. Pedregosa et al., "Scikit-learn: Machine Learning in Python," JMLR 12, 2011.
- OpenCV: https://opencv.org
- Pygame: https://www.pygame.org

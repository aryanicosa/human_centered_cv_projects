### Project task

## MVP
[x] detect 1 leg movement with knee as the center point of angles calculation

## Rep validity (anti-cheat)
[ ] detect foot contact with ground (heel/ankle height threshold) [P1]
[ ] track both legs and require AND condition for valid rep, also measure the legs angle delta for movement quality analysis [P1]
[ ] add ASCEND state so only full down-up cycles count
[ ] reject reps with large left/right knee angle asymmetry

## Signal quality
[ ] smooth knee angle over time (moving average / EMA) [P2]
[ ] add hysteresis or minimum frames per state transition [P2]
[ ] auto-select best-visible leg (or fuse both)

## Form coaching
[ ] detect partial depth vs full depth
[ ] hip hinge / forward lean warning
[ ] knee valgus (knee collapse) warning
[ ] rep tempo (eccentric/concentric duration)

## Product / engineering
[ ] split tracker into geometry, state machine, detector, renderer
[ ] unit tests for angle math and state machine [P1]
[ ] CLI for webcam vs video file + config thresholds
[ ] log session metrics to CSV/JSON
[ ] side-view / setup guidance overlay

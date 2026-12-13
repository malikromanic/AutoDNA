// Animation of the model parts (part 2).
//
// viewer.js calls setupAnimation(model) once after model.glb is loaded,
// then updateAnimation(dt) before every frame. The app (and test sliders)
// drive the animation only through setState({ rpm, speed, fuel }).

// Real motion is too fast to follow on screen, so everything is slowed down.
const SLOWDOWN = 20;

// Current vehicle state, set from outside via setState().
const state = { rpm: 0, speed: 0, fuel: 1 };

// Parts found in the model.
const parts = {};

// Crank angle in radians (0 = model as loaded).
let crankAngle = 0;

/**
 * Update the vehicle state that drives the animation.
 * Only the given keys are changed, e.g. setState({ rpm: 2000 }).
 * @param {{rpm?: number, speed?: number, fuel?: number}} values
 *   rpm: engine speed [1/min], speed: vehicle speed [km/h], fuel: tank level 0–1
 */
export function setState(values) {
  for (const key of Object.keys(state)) {
    if (typeof values[key] === 'number' && Number.isFinite(values[key])) {
      state[key] = values[key];
    }
  }
}

// Called once, after model.glb is loaded.
export function setupAnimation(model) {
  parts.crankshaft = model.getObjectByName('Crankshaft');
  parts.flywheel = model.getObjectByName('Flywheel');
}

// Called every frame. dt = seconds since the previous frame.
export function updateAnimation(dt) {
  if (!parts.crankshaft) return; // model not loaded yet
  updateEngine(dt);
}

// Crankshaft axis is local X of Engine_root.
function updateEngine(dt) {
  crankAngle += 2 * Math.PI * (state.rpm / 60) * dt / SLOWDOWN;
  crankAngle %= 2 * Math.PI;

  parts.crankshaft.rotation.x = crankAngle;
  if (parts.flywheel) parts.flywheel.rotation.x = crankAngle;
}

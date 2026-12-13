// Animation of the model parts (part 2).
//
// viewer.js calls setupAnimation(model) once after model.glb is loaded,
// then updateAnimation(dt) before every frame. The app (and test sliders)
// drive the animation only through setState({ rpm, speed, fuel }).

import * as THREE from 'three';

// Real motion is too fast to follow on screen, so everything is slowed down.
const SLOWDOWN = 20;

// Current vehicle state, set from outside via setState().
const state = { rpm: 0, speed: 0, fuel: 1 };

// Parts found in the model.
const parts = {};

// Engine geometry in Engine_root coordinates (crank axis = X, pistons move along Y).
const CRANK_RADIUS = 0.4;   // r
const ROD_LENGTH = 1.4;     // l
const CRANK_AXIS_Y = 0.294; // y0
// Phase of each cylinder relative to the crank angle: 0°, −120°, +120°.
const CYLINDER_PHASES = [0, -2 * Math.PI / 3, 2 * Math.PI / 3];

// Wheels (top-level nodes, so world X is the axle direction).
const TIRE_RADIUS = 0.32; // m
const WHEEL_AXIS = new THREE.Vector3(1, 0, 0);
const WHEEL_NAMES = [
  'Tire_FL', 'Tire_FR', 'Tire_RL', 'Tire_RR',
  // three.js strips dots from names: Disc_FL.001 -> Disc_FL001
  'Disc_FL', 'Disc_FL001', 'Disc_FL002', 'Disc_FL003',
];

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
  parts.cylinders = CYLINDER_PHASES.map((phase, i) => ({
    phase,
    piston: model.getObjectByName(`Piston_${i + 1}`),
    rod: model.getObjectByName(`ConRod_${i + 1}`),
  }));

  parts.wheels = WHEEL_NAMES.map((name) => model.getObjectByName(name)).filter(Boolean);
  for (const wheel of parts.wheels) {
    if (wheel.name.startsWith('Tire_')) addWheelMarker(wheel);
  }
}

// Tires are uniform, so rotation is hard to see: add a coloured block on each tire.
// In tire local space the axle is Y and the tread lies in the XZ plane.
const markerGeometry = new THREE.BoxGeometry(0.07, 0.21, 0.05);
const markerMaterial = new THREE.MeshStandardMaterial({ color: 0xffc107, roughness: 0.5 });
function addWheelMarker(tire) {
  const marker = new THREE.Mesh(markerGeometry, markerMaterial);
  marker.name = `${tire.name}_marker`;
  marker.position.set(0.24, 0, 0);
  tire.add(marker);
}

// Called every frame. dt = seconds since the previous frame.
export function updateAnimation(dt) {
  if (!parts.crankshaft) return; // model not loaded yet
  updateEngine(dt);
  updateWheels(dt);
}

// Crankshaft axis is local X of Engine_root.
function updateEngine(dt) {
  crankAngle += 2 * Math.PI * (state.rpm / 60) * dt / SLOWDOWN;
  crankAngle %= 2 * Math.PI;

  parts.crankshaft.rotation.x = crankAngle;
  if (parts.flywheel) parts.flywheel.rotation.x = crankAngle;

  for (const { phase, piston, rod } of parts.cylinders) {
    const p = crankAngle + phase;
    const side = CRANK_RADIUS * Math.sin(p); // crank pin offset sideways from the cylinder axis
    // Slider-crank: piston pin height above the crank axis.
    const y = CRANK_AXIS_Y + CRANK_RADIUS * Math.cos(p)
      + Math.sqrt(ROD_LENGTH * ROD_LENGTH - side * side);

    if (piston) piston.position.y = y;
    if (rod) {
      // The rod's origin is at the piston pin, so it moves with the piston and tilts towards the crank pin.
      rod.position.y = y;
      rod.rotation.x = -Math.asin(side / ROD_LENGTH);
    }
  }
}

// Speed in km/h -> wheel angle. Positive angle = driving forward.
function updateWheels(dt) {
  const angle = (state.speed / 3.6) / TIRE_RADIUS * dt / SLOWDOWN;
  if (angle === 0) return;
  for (const wheel of parts.wheels) {
    wheel.rotateOnWorldAxis(WHEEL_AXIS, angle);
  }
}

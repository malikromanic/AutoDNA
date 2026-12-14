// Test controls and the bridge to the app.
//
// Everything that changes the animation goes through setState({ rpm, speed, fuel }).
// This module gives two ways to call it:
//   1. window.autodna.setState(...) – the PyQt app calls it with runJavaScript().
//   2. HTML sliders in the page – for testing in a normal browser.
// Inside the app (URL contains ?embedded) the HTML sliders are not shown,
// because the app has its own sliders in a side panel.

// One entry per slider. `scale` converts the slider value to the state value.
const SLIDERS = [
  { key: 'rpm',   label: 'Engine speed', unit: 'rpm',  min: 0, max: 7000, step: 50, scale: 1 },
  { key: 'speed', label: 'Speed',        unit: 'km/h', min: 0, max: 200,  step: 1,  scale: 1 },
  { key: 'fuel',  label: 'Fuel',         unit: '%',    min: 0, max: 100,  step: 1,  scale: 0.01 },
];

/**
 * Expose the app bridge and, outside the app, add test sliders to the page.
 * @param {(values: object) => void} setState  from animation.js
 * @param {{rpm: number, speed: number, fuel: number}} initial  starting values
 */
export function createControls(setState, initial) {
  window.autodna = { setState };

  const embedded = new URLSearchParams(window.location.search).has('embedded');
  if (!embedded) document.body.appendChild(buildPanel(setState, initial));
}

function buildPanel(setState, initial) {
  const panel = document.createElement('div');
  panel.id = 'controls';
  panel.style.cssText = `
    position: absolute; top: 12px; right: 12px; width: 220px;
    padding: 10px 14px; border-radius: 8px;
    background: rgba(0, 0, 0, 0.55); color: #fff;
    font: 13px sans-serif; user-select: none;`;

  for (const def of SLIDERS) {
    const row = document.createElement('label');
    row.style.cssText = 'display: block; margin: 6px 0;';

    const text = document.createElement('div');
    const input = document.createElement('input');
    input.type = 'range';
    input.min = def.min;
    input.max = def.max;
    input.step = def.step;
    input.value = initial[def.key] / def.scale;
    input.style.width = '100%';

    const show = () => { text.textContent = `${def.label}: ${input.value} ${def.unit}`; };
    input.addEventListener('input', () => {
      setState({ [def.key]: Number(input.value) * def.scale });
      show();
    });
    show();

    row.append(text, input);
    panel.appendChild(row);
  }
  return panel;
}

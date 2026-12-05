// Score groundstroke detections on labeled, held-out windows.
const groundstrokes = ['forehand', 'backhand'];
const labels = [...groundstrokes, 'no_shot'];
const predictions = [...labels, 'mixed'];

export function scoreGroundstrokes(references, runs) {
  const byClip = new Map(runs.map(run => [run.clipId, run]));
  const referenceIds = new Set(references.map(row => row.clip_id));
  if (!references.length || references.length !== referenceIds.size ||
      references.length !== runs.length || byClip.size !== runs.length ||
      references.some(row => !byClip.has(row.clip_id))) {
    throw new Error('Evaluation requires exactly one result for every scored clip');
  }

  const confusion = Object.fromEntries(labels.map(label =>
    [label, Object.fromEntries(predictions.map(prediction => [prediction, 0]))]));
  const clips = references.map(({clip_id: clipId, label}) => {
    const run = byClip.get(clipId);
    if (run.error || !Array.isArray(run.events) ||
        !Number.isInteger(run.classifiedWindows) || run.classifiedWindows < 0) {
      throw new Error(`Invalid inference result: ${clipId}`);
    }
    const expected = label === 'unsure' ? 'no_shot' : label;
    if (!labels.includes(expected)) throw new Error(`Unknown groundstroke reference: ${label}`);
    const predictedPositives = groundstrokes.filter(stroke => run.events.some(event => event.stroke === stroke));
    const predicted = predictedPositives.length === 2 ? 'mixed' : predictedPositives[0] ?? 'no_shot';
    confusion[expected][predicted]++;
    return {clipId, expected, predicted, predictedPositives, classifiedWindows: run.classifiedWindows};
  });

  const perClass = {};
  for (const label of labels) {
    const matches = row => label === 'no_shot' ? row.predicted === label : row.predictedPositives.includes(label);
    const support = clips.filter(row => row.expected === label).length;
    const predicted = clips.filter(matches).length;
    const correct = clips.filter(row => row.expected === label && matches(row)).length;
    perClass[label] = {
      support, correct, predicted, falsePositives: predicted - correct, falseNegatives: support - correct,
      precision: predicted ? correct / predicted : null, recall: support ? correct / support : null,
    };
  }
  return {
    scoringPolicy: 'forehand-backhand-positives-v1',
    total: clips.length,
    correct: clips.filter(row => row.predicted === row.expected).length,
    trackingFailures: clips.filter(row => row.classifiedWindows === 0).length,
    perClass, confusion, clips,
  };
}

// Feedback dialog: posts to Formspree with fetch so the page (and any finished analysis) stays put.
const dialog = document.querySelector('#feedback-dialog');
const form = document.querySelector('#feedback-form');
const status = document.querySelector('#feedback-status');
const submitButton = form.querySelector('button[type="submit"]');

function showStatus(text, isError = false) {
  status.textContent = text;
  status.classList.toggle('error', isError);
}

let closeTimer;

document.querySelector('#open-feedback').addEventListener('click', () => {
  clearTimeout(closeTimer);
  showStatus('');
  dialog.showModal();
  form.querySelector('#feedback-message').focus();
});
document.querySelector('#close-feedback').addEventListener('click', () => dialog.close());
// Close on a click on the backdrop (the dialog element itself, outside its content box).
dialog.addEventListener('click', event => {
  if (event.target !== dialog) return;
  const box = dialog.getBoundingClientRect();
  const inside = event.clientX >= box.left && event.clientX <= box.right
    && event.clientY >= box.top && event.clientY <= box.bottom;
  if (!inside) dialog.close();
});

form.addEventListener('submit', async event => {
  event.preventDefault();
  const data = new FormData(form);
  data.set('browser', navigator.userAgent);
  data.set('shots_detected', document.querySelector('#count')?.textContent ?? '');
  submitButton.disabled = true;
  showStatus('Sending…');
  try {
    const response = await fetch(form.action, {
      method: 'POST',
      body: data,
      headers: {Accept: 'application/json'},
    });
    if (!response.ok) {
      const body = await response.json().catch(() => ({}));
      const message = body.errors?.map(error => error.message).join(', ');
      throw new Error(message || `Request failed (${response.status})`);
    }
    form.reset();
    showStatus('Thanks! Your feedback was sent.');
    window.gtag?.('event', 'feedback_submit');
    closeTimer = setTimeout(() => dialog.close(), 1500);
  } catch (error) {
    showStatus(`Couldn't send: ${error.message}. Please try again.`, true);
  } finally {
    submitButton.disabled = false;
  }
});

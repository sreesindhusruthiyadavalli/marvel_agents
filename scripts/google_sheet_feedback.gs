/**
 * Google Apps Script web app that appends app feedback to a Google Sheet.
 *
 * Setup:
 * 1. Create a Google Sheet and open Extensions -> Apps Script.
 * 2. Paste this file, then set SHEET_NAME and, optionally, SHARED_TOKEN.
 * 3. Deploy -> New deployment -> Web app. Execute as "Me", and allow access
 *    to "Anyone" (the app posts server-side without a Google login).
 * 4. Copy the /exec URL into GOOGLE_SHEET_WEBHOOK_URL and the token into
 *    GOOGLE_SHEET_WEBHOOK_TOKEN, then set FEEDBACK_BACKEND = "google_sheet".
 *
 * The app posts JSON with timestamp, mode, question, answer, rating, comment,
 * and metadata. It follows the Apps Script 302 redirect while preserving POST.
 */

const SHEET_NAME = 'Feedback';
// Leave empty to disable the check, or match GOOGLE_SHEET_WEBHOOK_TOKEN.
const SHARED_TOKEN = '';

const COLUMNS = [
  'timestamp', 'mode', 'question', 'answer', 'rating', 'comment', 'metadata',
];

function doPost(e) {
  try {
    const body = JSON.parse((e && e.postData && e.postData.contents) || '{}');
    if (SHARED_TOKEN && body.token !== SHARED_TOKEN) {
      return respond({ ok: false, error: 'unauthorized' });
    }
    const spreadsheet = SpreadsheetApp.getActiveSpreadsheet();
    const sheet = spreadsheet.getSheetByName(SHEET_NAME) || spreadsheet.insertSheet(SHEET_NAME);
    if (sheet.getLastRow() === 0) {
      sheet.appendRow(COLUMNS);
    }
    sheet.appendRow([
      body.timestamp || new Date().toISOString(),
      body.mode || '',
      body.question || '',
      body.answer || '',
      body.rating || '',
      body.comment || '',
      JSON.stringify(body.metadata || {}),
    ]);
    return respond({ ok: true });
  } catch (error) {
    return respond({ ok: false, error: String(error) });
  }
}

function respond(value) {
  return ContentService.createTextOutput(JSON.stringify(value))
    .setMimeType(ContentService.MimeType.JSON);
}

const API_BASE_URL = "http://127.0.0.1:8000";

export async function predictURL(url) {
  const response = await fetch(`${API_BASE_URL}/predict/url`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      url: url,
    }),
  });

  if (!response.ok) {
    throw new Error(`URL API error: ${response.status}`);
  }

  return await response.json();
}

export async function predictEmail(subject, sender, body) {
  const response = await fetch(`${API_BASE_URL}/predict/email`, {
    method: "POST",
    headers: {
      "Content-Type": "application/json",
    },
    body: JSON.stringify({
      subject: subject,
      sender: sender,
      body: body,
    }),
  });

  if (!response.ok) {
    throw new Error(`Email API error: ${response.status}`);
  }

  return await response.json();
}
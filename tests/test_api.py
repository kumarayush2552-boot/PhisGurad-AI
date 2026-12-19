def test_health_check(client):
    response = client.get("/health")

    assert response.status_code == 200
    assert response.json() == {
        "status": "ok",
        "message": "Phishing Detection API is running",
    }


def test_trusted_url_is_classified_as_legitimate(client):
    response = client.post(
        "/predict/url",
        json={"url": "https://github.com"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "url": "https://github.com",
        "hostname": "github.com",
        "prediction": "LEGITIMATE",
        "phishing_probability": 0.0,
        "legitimate_probability": 1.0,
        "method": "trusted_domain",
    }


def test_spoofed_trusted_domain_uses_model_prediction(client):
    response = client.post(
        "/predict/url",
        json={"url": "https://github.com.evil.invalid/verify"},
    )

    assert response.status_code == 200
    assert response.json() == {
        "url": "https://github.com.evil.invalid/verify",
        "hostname": "github.com.evil.invalid",
        "prediction": "PHISHING",
        "phishing_probability": 0.95,
        "legitimate_probability": 0.05,
        "method": "machine_learning",
    }


def test_email_prediction_returns_probabilities(client):
    response = client.post(
        "/predict/email",
        json={
            "subject": "Verify your account",
            "sender": "security@example.invalid",
            "body": "Please review your account.",
        },
    )

    assert response.status_code == 200
    assert response.json() == {
        "prediction": "PHISHING",
        "phishing_probability": 0.95,
        "legitimate_probability": 0.05,
    }


def test_url_request_requires_url(client):
    response = client.post("/predict/url", json={})

    assert response.status_code == 422

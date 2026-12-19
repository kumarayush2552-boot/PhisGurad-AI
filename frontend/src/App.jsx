import { useState } from "react";

const API_URL = "http://127.0.0.1:8000";

/* =========================================================
   FRIENDLY SHAP EXPLANATIONS
========================================================= */

const friendlyReasons = {
  term_account: {
    title: "Account-related language",
    description:
      "The message contains language related to an account.",
  },

  term_verify: {
    title: "Verification request",
    description:
      "The message asks the recipient to verify something.",
  },

  term_verification: {
    title: "Verification language",
    description:
      "The message contains verification-related language.",
  },

  term_password: {
    title: "Password-related language",
    description:
      "The message contains language related to passwords.",
  },

  term_login: {
    title: "Login-related language",
    description:
      "The message contains language related to logging in.",
  },

  term_signin: {
    title: "Sign-in language",
    description:
      "The message contains language related to signing in.",
  },

  term_security: {
    title: "Security-related language",
    description:
      "The message contains security-related language.",
  },

  term_suspended: {
    title: "Account suspension language",
    description:
      "The message refers to a suspended or restricted account.",
  },

  term_suspension: {
    title: "Account suspension language",
    description:
      "The message contains language about account suspension.",
  },

  term_confirmation: {
    title: "Confirmation request",
    description:
      "The message asks the recipient to confirm something.",
  },

  term_click_here: {
    title: "Call to action",
    description:
      "The message contains a direct instruction to click.",
  },

  term_update_your: {
    title: "Update request",
    description:
      "The message asks the recipient to update information.",
  },

  term_payment: {
    title: "Payment-related language",
    description:
      "The message contains payment-related language.",
  },

  term_billing: {
    title: "Billing-related language",
    description:
      "The message contains billing-related language.",
  },

  term_bank: {
    title: "Bank-related language",
    description:
      "The message contains bank-related language.",
  },

  term_wallet: {
    title: "Wallet-related language",
    description:
      "The message contains wallet-related language.",
  },

  term_invoice: {
    title: "Invoice-related language",
    description:
      "The message contains invoice-related language.",
  },

  term_limited_time: {
    title: "Time-sensitive language",
    description:
      "The message contains language suggesting limited time.",
  },

  term_action_required: {
    title: "Action required",
    description:
      "The message asks the recipient to take an action.",
  },

  term_reset: {
    title: "Password reset language",
    description:
      "The message contains password-reset related language.",
  },

  has_ip: {
    title: "IP address in the URL",
    description:
      "The website address uses an IP address instead of a normal domain name.",
  },

  has_suspicious_words: {
    title: "Suspicious URL wording",
    description:
      "The URL contains wording commonly associated with suspicious websites.",
  },

  has_at: {
    title: "Unusual URL structure",
    description:
      "The URL contains an @ symbol, which can be used in deceptive URLs.",
  },

  has_double_slash: {
    title: "Unusual URL structure",
    description:
      "The URL contains an unusual double-slash pattern.",
  },

  is_shortened: {
    title: "Shortened URL",
    description:
      "The URL appears to use a URL-shortening service.",
  },

  long_digit_sequence: {
    title: "Long numeric sequence",
    description:
      "The URL contains an unusually long sequence of numbers.",
  },

  long_alphanumeric_token: {
    title: "Unusual URL token",
    description:
      "The URL contains a long combination of letters and numbers.",
  },

  high_entropy: {
    title: "Unusual URL complexity",
    description:
      "The URL has a relatively complex character pattern.",
  },
};


/* =========================================================
   TESTED SYNTHETIC EXAMPLES
========================================================= */

const normalUrlExamples = [
  "https://test.com/about",
  "https://test.com/login",
  "https://test.com/home",
  "https://example.com/support/contact",
  "https://example.com/services",
  "https://example.com/user/profile",
  "https://example.com/products",
  "https://example.com/help/contact",
];

const suspiciousUrlExamples = [
  "http://192.0.2.10/account/verify/login",
  "http://secure-login.example.com@192.0.2.10/verify",
  "http://account-verification.example.com/login/update",
];

const normalEmailExamples = [
  {
    subject: "Weekly project update",
    sender: "team@example.com",
    body:
      "Hi team,\n\nHere is the weekly project update. Please review the attached progress summary before our next meeting.\n\nRegards,\nProject Team",
  },

  {
    subject: "Meeting schedule for tomorrow",
    sender: "manager@example.com",
    body:
      "Hello,\n\nThe meeting is scheduled for tomorrow at 10:00 AM. Please join using the usual meeting details.\n\nThanks.",
  },

  {
    subject: "Your order has been shipped",
    sender: "orders@example.com",
    body:
      "Your order has been shipped successfully. You can review your order details through your usual account.\n\nThank you.",
  },
];

const suspiciousEmailExamples = [
  {
    subject: "Your account needs verification",
    sender: "security@example.com",
    body:
      "Please verify your account by clicking the link below. Your account may be suspended if you do not complete the verification immediately.",
  },

  {
    subject: "URGENT: Password reset required",
    sender: "account-security@example.com",
    body:
      "Your password needs to be updated immediately. Click here to verify your account and reset your password.",
  },

  {
    subject: "Payment verification required",
    sender: "billing@example.com",
    body:
      "Your payment could not be processed. Please confirm your billing information and verify your account to avoid suspension.",
  },
];


/* =========================================================
   SHAP FRIENDLY REASONS
========================================================= */

function getFriendlyReasons(explanation) {
  return explanation
    .filter((item) => Number(item.shap_value) > 0)
    .filter((item) => friendlyReasons[item.feature])
    .sort(
      (a, b) =>
        Math.abs(Number(b.shap_value)) -
        Math.abs(Number(a.shap_value))
    )
    .slice(0, 3)
    .map((item) => ({
      ...friendlyReasons[item.feature],
      feature: item.feature,
      shapValue: Number(item.shap_value),
    }));
}


/* =========================================================
   MODEL RISK / PHISHING SIGNAL LEVEL
========================================================= */

function getRiskLevel(phishingProbability) {
  if (phishingProbability <= 5) {
    return {
      key: "very-low",
      label: "MINIMAL PHISHING SIGNAL",
      icon: "✓",
      description:
        "The model detects very little phishing-related signal.",
    };
  }

  if (phishingProbability <= 20) {
    return {
      key: "low",
      label: "LOW PHISHING SIGNAL",
      icon: "✓",
      description:
        "The model detects relatively few phishing-related patterns.",
    };
  }

  if (phishingProbability <= 35) {
    return {
      key: "lower",
      label: "LOWER PHISHING SIGNAL",
      icon: "✓",
      description:
        "The model leans away from phishing, but this does not guarantee legitimacy.",
    };
  }

  if (phishingProbability <= 50) {
    return {
      key: "inconclusive",
      label: "INCONCLUSIVE",
      icon: "⚠",
      description:
        "The model does not have enough evidence for a clear classification.",
    };
  }

  if (phishingProbability <= 65) {
    return {
      key: "elevated",
      label: "ELEVATED PHISHING SIGNAL",
      icon: "⚠",
      description:
        "The model detects more phishing-related evidence and is beginning to lean toward phishing.",
    };
  }

  if (phishingProbability <= 80) {
    return {
      key: "high",
      label: "HIGH PHISHING SIGNAL",
      icon: "⚠",
      description:
        "The model detects substantial patterns associated with phishing.",
    };
  }

  return {
    key: "very-high",
    label: "VERY HIGH PHISHING SIGNAL",
    icon: "!",
    description:
      "The model detects very strong patterns associated with phishing.",
  };
}


/* =========================================================
   RESULT MESSAGE
========================================================= */

function getResultMessage(riskLevel) {
  switch (riskLevel.key) {
    case "very-low":
      return "The model detected very little phishing signal. Still verify unexpected links before interacting with them.";

    case "low":
      return "The model detected limited phishing signal. This does not guarantee that the content is legitimate.";

    case "lower":
      return "The model leans toward non-phishing patterns, but unexpected links should still be verified.";

    case "inconclusive":
      return "The model cannot confidently distinguish between phishing and non-phishing patterns. Verify the source before proceeding.";

    case "elevated":
      return "The model is showing patterns associated with phishing. Verify the website or sender before interacting with it.";

    case "high":
      return "The model detected strong phishing signals. Avoid interacting with the content until it has been verified.";

    case "very-high":
      return "The model detected very strong phishing signals. Avoid clicking links or providing sensitive information.";

    default:
      return "Review the result carefully before interacting with the content.";
  }
}


/* =========================================================
   RANDOM EXAMPLE
========================================================= */

function getRandomExample(examples) {
  return examples[Math.floor(Math.random() * examples.length)];
}


/* =========================================================
   MAIN APP
========================================================= */

function App() {
  const [mode, setMode] = useState("url");

  const [darkMode, setDarkMode] = useState(false);

  const [url, setUrl] = useState("");

  const [email, setEmail] = useState({
    subject: "",
    sender: "",
    body: "",
  });

  const [result, setResult] = useState(null);

  const [explanation, setExplanation] = useState([]);

  const [showTechnical, setShowTechnical] = useState(false);

  const [loading, setLoading] = useState(false);

  const [loadingStage, setLoadingStage] = useState("");

  const [error, setError] = useState("");


  /* =========================================================
     RESET
  ========================================================= */

  const resetResults = () => {
    setResult(null);
    setExplanation([]);
    setShowTechnical(false);
    setError("");
  };


  /* =========================================================
     CLEAR INPUT
  ========================================================= */

  const clearInput = () => {
    setUrl("");

    setEmail({
      subject: "",
      sender: "",
      body: "",
    });

    resetResults();
  };


  /* =========================================================
     LOAD URL EXAMPLE
  ========================================================= */

  const loadUrlExample = (type) => {
    const examples =
      type === "normal"
        ? normalUrlExamples
        : suspiciousUrlExamples;

    const selected = getRandomExample(examples);

    setUrl(selected);

    setResult(null);
    setExplanation([]);
    setShowTechnical(false);
    setError("");
  };


  /* =========================================================
     LOAD EMAIL EXAMPLE
  ========================================================= */

  const loadEmailExample = (type) => {
    const examples =
      type === "normal"
        ? normalEmailExamples
        : suspiciousEmailExamples;

    const selected = getRandomExample(examples);

    setEmail({
      subject: selected.subject,
      sender: selected.sender,
      body: selected.body,
    });

    setResult(null);
    setExplanation([]);
    setShowTechnical(false);
    setError("");
  };


  /* =========================================================
     ANALYZE URL
  ========================================================= */

  const analyzeUrl = async () => {
    if (!url.trim()) {
      setError("Please enter a URL.");
      return;
    }

    setLoading(true);
    setLoadingStage("Analyzing URL...");
    setError("");
    setResult(null);
    setExplanation([]);
    setShowTechnical(false);

    try {
      const predictionResponse = await fetch(
        `${API_URL}/predict/url`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            url: url.trim(),
          }),
        }
      );

      if (!predictionResponse.ok) {
        throw new Error("URL prediction failed.");
      }

      const prediction = await predictionResponse.json();

      setLoadingStage("Generating explanation...");

      const explanationResponse = await fetch(
        `${API_URL}/explain/url`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify({
            url: url.trim(),
          }),
        }
      );

      if (!explanationResponse.ok) {
        throw new Error("URL explanation failed.");
      }

      const explanationData =
        await explanationResponse.json();

      setResult(prediction);

      setExplanation(
        explanationData.top_features || []
      );
    } catch (err) {
      setError(
        "Could not connect to the backend. Make sure FastAPI is running."
      );
    } finally {
      setLoading(false);
      setLoadingStage("");
    }
  };


  /* =========================================================
     ANALYZE EMAIL
  ========================================================= */

  const analyzeEmail = async () => {
    if (
      !email.subject.trim() &&
      !email.body.trim()
    ) {
      setError(
        "Please enter an email subject or body."
      );

      return;
    }

    setLoading(true);
    setLoadingStage("Analyzing email...");
    setError("");
    setResult(null);
    setExplanation([]);
    setShowTechnical(false);

    try {
      const predictionResponse = await fetch(
        `${API_URL}/predict/email`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify(email),
        }
      );

      if (!predictionResponse.ok) {
        throw new Error(
          "Email prediction failed."
        );
      }

      const prediction =
        await predictionResponse.json();

      setLoadingStage(
        "Generating explanation..."
      );

      const explanationResponse = await fetch(
        `${API_URL}/explain/email`,
        {
          method: "POST",
          headers: {
            "Content-Type": "application/json",
          },
          body: JSON.stringify(email),
        }
      );

      if (!explanationResponse.ok) {
        throw new Error(
          "Email explanation failed."
        );
      }

      const explanationData =
        await explanationResponse.json();

      setResult(prediction);

      setExplanation(
        explanationData.top_features || []
      );
    } catch (err) {
      setError(
        "Could not connect to the backend. Make sure FastAPI is running."
      );
    } finally {
      setLoading(false);
      setLoadingStage("");
    }
  };


  /* =========================================================
     ANALYZE
  ========================================================= */

  const analyze = () => {
    if (mode === "url") {
      analyzeUrl();
    } else {
      analyzeEmail();
    }
  };


  /* =========================================================
     RESULT VALUES
  ========================================================= */

  const phishingProbability = result
    ? Number(result.phishing_probability || 0) * 100
    : 0;

  const legitimateProbability = result
    ? Number(result.legitimate_probability || 0) * 100
    : 0;

  const riskLevel =
    result
      ? getRiskLevel(phishingProbability)
      : null;

  const friendlyReasons =
    getFriendlyReasons(explanation);


  /* =========================================================
     RENDER
  ========================================================= */

  return (
    <div
      className={
        darkMode
          ? "app dark-mode"
          : "app"
      }
    >

      {/* =====================================================
          NAVBAR
      ===================================================== */}

      <header className="navbar">

        <div className="brand">

          <div className="brand-icon">
            P
          </div>

          <div>
            <h1>PhishGuard AI</h1>

            <span>
              AI-Based Phishing Detection
            </span>
          </div>

        </div>


        <div className="nav-actions">

          <div className="status">

            <span className="status-dot"></span>

            ML API

          </div>


          <button
            className="theme-toggle"
            onClick={() =>
              setDarkMode(!darkMode)
            }
            aria-label="Toggle dark mode"
            title={
              darkMode
                ? "Switch to light mode"
                : "Switch to dark mode"
            }
          >
            {darkMode ? "☀️" : "🌙"}
          </button>

        </div>

      </header>


      {/* =====================================================
          MAIN
      ===================================================== */}

      <main className="container">


        {/* ===================================================
            HERO
        =================================================== */}

        <section className="hero">

          <p className="eyebrow">
            MACHINE LEARNING SECURITY
          </p>

          <h2>
            Detect phishing before
            <br />
            <span>it becomes a threat.</span>
          </h2>

          <p className="hero-description">
            Analyze suspicious URLs and emails using
            machine learning models with explainable AI.
          </p>

        </section>


        {/* ===================================================
            ANALYZER
        =================================================== */}

        <section className="analyzer-card">

          {/* TABS */}

          <div className="tabs">

            <button
              className={
                mode === "url"
                  ? "tab active"
                  : "tab"
              }
              onClick={() => {
                setMode("url");
                resetResults();
              }}
            >
              URL Analysis
            </button>


            <button
              className={
                mode === "email"
                  ? "tab active"
                  : "tab"
              }
              onClick={() => {
                setMode("email");
                resetResults();
              }}
            >
              Email Analysis
            </button>

          </div>


          {/* FORM */}

          <div className="form-area">

            {mode === "url" ? (

              <>
                <label>
                  Website URL
                </label>

                <input
                  type="text"
                  placeholder="https://example.com/login"
                  value={url}
                  onChange={(e) =>
                    setUrl(e.target.value)
                  }
                  onKeyDown={(e) => {
                    if (e.key === "Enter") {
                      analyze();
                    }
                  }}
                />

                <p className="hint">
                  Enter the complete URL you want
                  to analyze.
                </p>


                {/* URL EXAMPLES */}

                <div className="example-box">

                  <div className="example-header">

                    <span>
                      TRY AN EXAMPLE
                    </span>

                    <button
                      className="clear-button"
                      onClick={clearInput}
                    >
                      Clear
                    </button>

                  </div>


                  <div className="example-buttons">

                    <button
                      className="example-button"
                      onClick={() =>
                        loadUrlExample("normal")
                      }
                    >
                      Low-Risk URL
                    </button>

                    <button
                      className="example-button"
                      onClick={() =>
                        loadUrlExample("suspicious")
                      }
                    >
                      Suspicious URL
                    </button>

                  </div>


                  <p className="example-note">
                    Each click loads a different
                    synthetic example selected from
                    model-tested inputs.
                  </p>

                </div>

              </>

            ) : (

              <>

                <label>
                  Email Subject
                </label>

                <input
                  type="text"
                  placeholder="Your account needs verification"
                  value={email.subject}
                  onChange={(e) =>
                    setEmail({
                      ...email,
                      subject: e.target.value,
                    })
                  }
                />


                <label>
                  Email Sender
                </label>

                <input
                  type="text"
                  placeholder="security@example.com"
                  value={email.sender}
                  onChange={(e) =>
                    setEmail({
                      ...email,
                      sender: e.target.value,
                    })
                  }
                />


                <label>
                  Email Body
                </label>

                <textarea
                  placeholder="Enter the email content..."
                  value={email.body}
                  onChange={(e) =>
                    setEmail({
                      ...email,
                      body: e.target.value,
                    })
                  }
                  rows="7"
                />


                {/* EMAIL EXAMPLES */}

                <div className="example-box">

                  <div className="example-header">

                    <span>
                      TRY AN EXAMPLE
                    </span>

                    <button
                      className="clear-button"
                      onClick={clearInput}
                    >
                      Clear
                    </button>

                  </div>


                  <div className="example-buttons">

                    <button
                      className="example-button"
                      onClick={() =>
                        loadEmailExample("normal")
                      }
                    >
                      Normal Email
                    </button>

                    <button
                      className="example-button"
                      onClick={() =>
                        loadEmailExample("suspicious")
                      }
                    >
                      Suspicious Email
                    </button>

                  </div>


                  <p className="example-note">
                    Each click loads a different
                    synthetic email example.
                  </p>

                </div>

              </>

            )}


            {/* ERROR */}

            {error && (
              <div
                className="error"
                role="alert"
              >
                {error}
              </div>
            )}


            {/* LOADING */}

            {loading && (
              <div
                className="loading-state"
                aria-live="polite"
              >

                <span className="spinner"></span>

                <span>
                  {loadingStage}
                </span>

              </div>
            )}


            {/* ANALYZE */}

            <button
              className="analyze-button"
              onClick={analyze}
              disabled={loading}
            >

              {loading
                ? "Analyzing..."
                : "Analyze with AI →"}

            </button>

          </div>

        </section>


        {/* ===================================================
            RESULTS
        =================================================== */}

        {result && riskLevel && (

          <section className="results">


            {/* =================================================
                RESULT CARD
            ================================================= */}

            <div
              className={`result-card ${riskLevel.key}`}
            >

              <div className="result-main">

                <p className="result-label">
                  DETECTION RESULT
                </p>


                <h3>

                  <span className="result-icon">
                    {riskLevel.icon}
                  </span>

                  {riskLevel.label}

                </h3>


                <p>
                  {getResultMessage(
                    riskLevel
                  )}
                </p>

              </div>


              <div className="result-score">

                <div className="risk-pill">
                  {riskLevel.label}
                </div>


                <strong>
                  {phishingProbability.toFixed(1)}%
                </strong>


                <span>
                  phishing probability
                </span>

              </div>

            </div>


            {/* =================================================
                PROBABILITY VISUAL
            ================================================= */}

            <div className="probability-visual">

              <div className="probability-visual-header">

                <div>

                  <p className="eyebrow">
                    MODEL SIGNAL
                  </p>

                  <h3>
                    Phishing signal level
                  </h3>

                </div>


                <strong>
                  {phishingProbability.toFixed(1)}%
                </strong>

              </div>


              <div className="risk-scale">

                <div
                  className="risk-scale-marker"
                  style={{
                    left: `${Math.min(
                      Math.max(
                        phishingProbability,
                        0
                      ),
                      100
                    )}%`,
                  }}
                >
                  <span></span>
                </div>

              </div>


              <div className="risk-scale-labels">

                <span>0%</span>

                <span>20%</span>

                <span>35%</span>

                <span>50%</span>

                <span>65%</span>

                <span>80%</span>

                <span>100%</span>

              </div>


              <div className="current-signal">

                <span>
                  Current classification:
                </span>

                <strong>
                  {riskLevel.label}
                </strong>

              </div>

            </div>


            {/* =================================================
                PROBABILITY CARDS
            ================================================= */}

            <div className="probability-grid">

              <div className="metric">

                <div className="metric-heading">

                  <span>
                    Phishing Probability
                  </span>

                  <strong>
                    {phishingProbability.toFixed(2)}%
                  </strong>

                </div>


                <div className="probability-bar">

                  <div
                    className="probability-fill phishing-fill"
                    style={{
                      width: `${Math.min(
                        phishingProbability,
                        100
                      )}%`,
                    }}
                  ></div>

                </div>

              </div>


              <div className="metric">

                <div className="metric-heading">

                  <span>
                    Non-Phishing Probability
                  </span>

                  <strong>
                    {legitimateProbability.toFixed(2)}%
                  </strong>

                </div>


                <div className="probability-bar">

                  <div
                    className="probability-fill legitimate-fill"
                    style={{
                      width: `${Math.min(
                        legitimateProbability,
                        100
                      )}%`,
                    }}
                  ></div>

                </div>

              </div>

            </div>


            {/* =================================================
                HUMAN EXPLANATION
            ================================================= */}

            <div className="human-explanation">

              <div className="section-heading">

                <div>

                  <p className="eyebrow">
                    SIMPLE EXPLANATION
                  </p>

                  <h3>
                    Why did the model reach this result?
                  </h3>

                </div>

              </div>


              {riskLevel.key ===
                "inconclusive" ? (

                <>

                  <div className="friendly-reason uncertain-reason">

                    <div className="reason-icon">
                      ⚠
                    </div>

                    <div>

                      <strong>
                        The result is inconclusive
                      </strong>

                      <p>
                        The model found a mixture
                        of patterns and does not
                        have enough evidence for a
                        confident classification.
                      </p>

                    </div>

                  </div>


                  <div className="recommendation uncertain-recommendation">

                    <strong>
                      Verify before proceeding
                    </strong>

                    <ul>

                      <li>
                        Do not click the link yet.
                      </li>

                      <li>
                        Check the website address
                        carefully.
                      </li>

                      <li>
                        If needed, open the
                        organization's official
                        website separately.
                      </li>

                      <li>
                        Do not enter passwords or
                        sensitive information until
                        verified.
                      </li>

                    </ul>

                  </div>

                </>

              ) : (

                <>

                  {friendlyReasons.length > 0 ? (

                    <div className="friendly-reasons">

                      {friendlyReasons.map(
                        (reason, index) => (

                          <div
                            className="friendly-reason"
                            key={index}
                          >

                            <div className="reason-number">
                              {index + 1}
                            </div>

                            <div>

                              <strong>
                                {reason.title}
                              </strong>

                              <p>
                                {reason.description}
                              </p>

                            </div>

                          </div>

                        )
                      )}

                    </div>

                  ) : (

                    <div className="friendly-reason">

                      <div className="reason-icon">
                        i
                      </div>

                      <div>

                        <strong>
                          No major explainable
                          phishing indicators
                        </strong>

                        <p>
                          The model did not identify
                          any of the strongest
                          explainable phishing
                          indicators for this input.
                        </p>

                      </div>

                    </div>

                  )}


                  {/* SECURITY RECOMMENDATION */}

                  {phishingProbability >=
                    65 ? (

                    <div className="recommendation danger-recommendation">

                      <strong>
                        Recommended action
                      </strong>

                      <ul>

                        <li>
                          Avoid clicking links in
                          the content.
                        </li>

                        <li>
                          Do not provide passwords
                          or sensitive information.
                        </li>

                        <li>
                          Verify the sender or
                          website through an
                          independent trusted source.
                        </li>

                      </ul>

                    </div>

                  ) : phishingProbability >=
                    35 ? (

                    <div className="recommendation uncertain-recommendation">

                      <strong>
                        Recommended action
                      </strong>

                      <p>
                        Verify the source before
                        clicking links or entering
                        sensitive information.
                      </p>

                    </div>

                  ) : (

                    <div className="recommendation safe-recommendation">

                      <strong>
                        Still stay cautious
                      </strong>

                      <p>
                        A low phishing signal does
                        not guarantee legitimacy.
                        Be especially careful with
                        unexpected links or requests.
                      </p>

                    </div>

                  )}

                </>

              )}

            </div>


            {/* =================================================
                TECHNICAL SHAP
            ================================================= */}

            {explanation.length > 0 && (

              <div className="technical-card">

                <button
                  className="technical-toggle"
                  onClick={() =>
                    setShowTechnical(
                      !showTechnical
                    )
                  }
                >

                  <div>

                    <p className="eyebrow">
                      EXPLAINABLE AI
                    </p>

                    <h3>
                      Technical explanation
                    </h3>

                    <span>
                      View the SHAP features
                      influencing this prediction
                    </span>

                  </div>


                  <span className="toggle-arrow">
                    {showTechnical
                      ? "▲"
                      : "▼"}
                  </span>

                </button>


                {showTechnical && (

                  <div className="technical-content">

                    <p className="technical-description">
                      SHAP shows how each feature
                      influenced this individual
                      prediction. Positive values
                      push the model toward phishing,
                      while negative values push it
                      toward non-phishing.
                    </p>


                    <div className="feature-list">

                      {explanation.map(
                        (item, index) => (

                          <div
                            className="feature-row"
                            key={index}
                          >

                            <div className="feature-info">

                              <strong>
                                {item.feature}
                              </strong>

                              <span>
                                Value: {item.value}
                              </span>

                            </div>


                            <div
                              className={
                                item.direction ===
                                "PHISHING"
                                  ? "direction phishing"
                                  : "direction legitimate"
                              }
                            >

                              {item.direction ===
                              "PHISHING"
                                ? "+"
                                : "−"}

                              {Math.abs(
                                Number(
                                  item.shap_value
                                )
                              ).toFixed(3)}

                              <small>
                                {item.direction ===
                                "PHISHING"
                                  ? "PHISHING"
                                  : "NON-PHISHING"}
                              </small>

                            </div>

                          </div>

                        )
                      )}

                    </div>

                  </div>

                )}

              </div>

            )}


            {/* =================================================
                MODEL INFORMATION
            ================================================= */}

            <div className="model-info-card">

              <div className="section-heading">

                <div>

                  <p className="eyebrow">
                    MODEL INFORMATION
                  </p>

                  <h3>
                    How this result was generated
                  </h3>

                </div>

              </div>


              <div className="model-info-grid">

                <div className="model-info-item">

                  <span>
                    MODEL
                  </span>

                  <strong>
                    XGBoost
                  </strong>

                </div>


                <div className="model-info-item">

                  <span>
                    INPUT TYPE
                  </span>

                  <strong>
                    {mode === "url"
                      ? "URL"
                      : "Email"}
                  </strong>

                </div>


                <div className="model-info-item">

                  <span>
                    FEATURES
                  </span>

                  <strong>
                    {mode === "url"
                      ? "37 URL features"
                      : "43 email features"}
                  </strong>

                </div>


                <div className="model-info-item">

                  <span>
                    EXPLANATION
                  </span>

                  <strong>
                    SHAP
                  </strong>

                </div>


                <div className="model-info-item">

                  <span>
                    BACKEND
                  </span>

                  <strong>
                    FastAPI
                  </strong>

                </div>

              </div>


              <p className="model-note">
                The result represents the machine-learning
                model's prediction based on the extracted
                features. It should be treated as a security
                signal, not as a guarantee that content is
                legitimate or malicious.
              </p>

            </div>

          </section>

        )}


        {/* ===================================================
            METHODOLOGY
        =================================================== */}

        <section className="methodology">

          <div>

            <span>
              MODEL
            </span>

            <strong>
              XGBoost
            </strong>

          </div>


          <div>

            <span>
              EXPLANATION
            </span>

            <strong>
              SHAP
            </strong>

          </div>


          <div>

            <span>
              INPUTS
            </span>

            <strong>
              URL + Email
            </strong>

          </div>


          <div>

            <span>
              BACKEND
            </span>

            <strong>
              FastAPI
            </strong>

          </div>

        </section>


        {/* ===================================================
            HOW IT WORKS
        =================================================== */}

        <section className="how-it-works">

          <div className="section-heading centered">

            <p className="eyebrow">
              HOW IT WORKS
            </p>

            <h3>
              From suspicious content to an
              explainable result
            </h3>

            <p className="section-description">
              PhishGuard AI combines machine learning
              with explainable AI to analyze URLs
              and emails.
            </p>

          </div>


          <div className="steps">

            <div className="step">

              <div className="step-number">
                01
              </div>

              <h4>
                Input
              </h4>

              <p>
                Enter a suspicious website URL
                or email message for analysis.
              </p>

            </div>


            <div className="step">

              <div className="step-number">
                02
              </div>

              <h4>
                Feature Extraction
              </h4>

              <p>
                URL, text, sender and structural
                characteristics are extracted
                from the input.
              </p>

            </div>


            <div className="step">

              <div className="step-number">
                03
              </div>

              <h4>
                ML Detection
              </h4>

              <p>
                The XGBoost model analyzes the
                extracted features and estimates
                the phishing signal.
              </p>

            </div>


            <div className="step">

              <div className="step-number">
                04
              </div>

              <h4>
                Explainability
              </h4>

              <p>
                SHAP identifies the features that
                influenced the individual prediction.
              </p>

            </div>

          </div>

        </section>

      </main>


      {/* =====================================================
          FOOTER
      ===================================================== */}

      <footer>
        AI-Based Phishing Detection
        <span>•</span>
        Machine Learning + Explainable AI
      </footer>

    </div>
  );
}

export default App;
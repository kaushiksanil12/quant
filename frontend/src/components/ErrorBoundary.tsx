import { Component, type ErrorInfo, type ReactNode } from "react";

export interface ErrorBoundaryProps {
  scope: "page" | "chart";
  title: string;
  children: ReactNode;
}

interface ErrorBoundaryState {
  hasError: boolean;
  message: string;
}

/**
 * Graceful render-time error boundary isolated per page or per chart widget
 * so a single malformed row or rendering failure never takes down the terminal.
 */
export class ErrorBoundary extends Component<ErrorBoundaryProps, ErrorBoundaryState> {
  public override state: ErrorBoundaryState = { hasError: false, message: "" };

  public static getDerivedStateFromError(error: Error): ErrorBoundaryState {
    return {
      hasError: true,
      message: error.message || "Unexpected rendering error.",
    };
  }

  public override componentDidCatch(_error: Error, _info: ErrorInfo): void {
    // Intentionally silent in production UI; error details are shown inline.
  }

  private readonly handleReset = (): void => {
    this.setState({ hasError: false, message: "" });
  };

  public override render(): ReactNode {
    if (!this.state.hasError) {
      return this.props.children;
    }

    const isChart = this.props.scope === "chart";
    return (
      <div
        className={`error-panel error-boundary error-boundary-${this.props.scope}`}
        role="alert"
        data-testid={`error-boundary-${this.props.scope}`}
      >
        <h3>{isChart ? `Chart error: ${this.props.title}` : `Page error: ${this.props.title}`}</h3>
        <p style={{ margin: "0 0 8px" }}>{this.state.message}</p>
        <button type="button" className="btn" onClick={this.handleReset}>
          Retry {isChart ? "chart" : "view"}
        </button>
      </div>
    );
  }
}

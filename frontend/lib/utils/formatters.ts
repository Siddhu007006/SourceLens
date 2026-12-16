export function formatBytes(bytes: number): string {
  if (bytes < 1024) return `${bytes} B`;
  if (bytes < 1024 * 1024) return `${(bytes / 1024).toFixed(1)} KB`;
  return `${(bytes / (1024 * 1024)).toFixed(1)} MB`;
}

export function getUserFriendlyError(err: unknown): string {
  if (!(err instanceof Error)) return "An unexpected error occurred.";
  const message = err.message.toLowerCase();
  if (message.includes("fetch") || message.includes("network")) return "Network connection failed.";
  if (message.includes("timeout")) return "Request timed out.";
  if (message.includes("404")) return "Service not available.";
  if (message.includes("500")) return "Server error.";
  return err.message;
}
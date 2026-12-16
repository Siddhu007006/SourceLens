import type { Metadata } from "next";
import type { ReactNode } from "react";
import "./globals.css";

export const metadata: Metadata = {
  title: "SourceLens",
  description: "Ask. Explore. Understand. — Intelligent source exploration and evidence-backed answers.",
};

export default function RootLayout({ children }: Readonly<{ children: ReactNode }>) {
  return (
    <html lang="en">
      <head>
        <link rel="icon" href="data:image/svg+xml,<svg xmlns='http://www.w3.org/2000/svg' viewBox='0 0 20 20'><circle cx='10' cy='10' r='7' stroke='%23C45C20' stroke-width='2' fill='none'/><circle cx='10' cy='10' r='3' fill='%23C45C20'/></svg>" />
      </head>
      <body>{children}</body>
    </html>
  );
}
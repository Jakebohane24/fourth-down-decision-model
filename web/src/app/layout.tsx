import type { Metadata } from "next";
import "./globals.css";

export const metadata: Metadata = {
  title: "Fourth Down Decision Lab",
  description: "Compare going for it, kicking a field goal and punting on historical NFL fourth downs or a play you design.",
};

export default function RootLayout({ children }: Readonly<{ children: React.ReactNode }>) {
  return (
    <html lang="en">
      <body>{children}</body>
    </html>
  );
}


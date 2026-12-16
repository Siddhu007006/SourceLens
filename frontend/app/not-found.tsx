export default function NotFound() {
  return (
    <div style={{
      display: 'flex',
      flexDirection: 'column',
      alignItems: 'center',
      justifyContent: 'center',
      minHeight: '100vh',
      textAlign: 'center',
      padding: '24px'
    }}>
      <h1 style={{ fontSize: '48px', margin: '0 0 16px', color: 'var(--text-primary)' }}>404</h1>
      <p style={{ fontSize: '18px', color: 'var(--text-secondary)', margin: '0 0 24px' }}>Page not found</p>
      <a href="/" style={{ color: 'var(--accent-primary)', textDecoration: 'none', fontWeight: 500 }}>Return to SourceLens</a>
    </div>
  );
}
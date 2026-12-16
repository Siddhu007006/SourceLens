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
      <h1 style={{ fontSize: '48px', margin: '0 0 16px' }}>404</h1>
      <p style={{ fontSize: '18px', color: '#8997a9', margin: '0 0 24px' }}>Page not found</p>
      <a href="/" style={{ color: '#8dc6ff', textDecoration: 'none' }}>Return to knowledge base</a>
    </div>
  );
}
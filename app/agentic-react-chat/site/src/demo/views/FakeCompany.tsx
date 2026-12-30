/** The homepage of Fake Company Ltd, which sells counterfeits and says so. It's the app around the
 *  chat in the Customer Service view, so it is ordinary HTML with its own look. */
export function FakeCompany() {
    return (
        <div className="fake-co">
            <header className="fake-co-nav">
                <span className="fake-co-logo">
                    <span className="fake-co-logo-mark" aria-hidden="true">F</span>
                    Fake Company <small>Ltd</small>
                </span>
                <nav aria-label="Fake Company">
                    <span>Shop</span>
                    <span>About</span>
                    <s>Authenticity</s>
                </nav>
            </header>

            <section className="fake-co-hero">
                <p className="fake-co-kicker">Genuinely fake since 2019</p>
                <h2>Luxury, minus the luxury.</h2>
                <p>
                    Counterfeits so honest, we put it in our name. Every product is hand-faked by
                    artisans who have never seen the real thing.
                </p>
                <span className="fake-co-cta">Browse the fakes</span>
            </section>

            <section className="fake-co-products" aria-label="Products">
                {PRODUCTS.map(product => (
                    <article key={product.name} className="fake-co-product">
                        <div className="fake-co-art" style={{ background: product.backdrop }}>{product.art}</div>
                        <h3>{product.name}</h3>
                        <p className="fake-co-price">
                            {product.price} <s>{product.was}</s>
                        </p>
                        <p className="fake-co-blurb">{product.blurb}</p>
                    </article>
                ))}
            </section>

            <section className="fake-co-quote">
                <span aria-label="Five stars">★★★★★</span>
                <q>Exactly as fake as described.</q>
                <span>— A satisfied customer, probably</span>
            </section>

            <footer className="fake-co-footer">
                © Fake Company Ltd. None of our products are real, and neither is this company.
            </footer>
        </div>
    );
}

const PRODUCTS = [
    {
        name: 'Fake Rolex',
        price: '$49',
        was: '$12,500',
        blurb: 'Oyster Perpetual-ish. Right twice a day, guaranteed.',
        backdrop: 'radial-gradient(circle at 50% 40%, #fff7d6, #f2d78b)',
        art: <WatchArt />,
    },
    {
        name: 'Fake Ferrari',
        price: '$1,999',
        was: '$276,000',
        blurb: 'Pedal-powered. The vroom is sold separately.',
        backdrop: 'linear-gradient(180deg, #ffe3dc, #ffb8a8)',
        art: <CarArt />,
    },
    {
        name: 'Fake Singularity',
        price: '$9.99',
        was: '∞',
        blurb: 'Infinitely dense, infinitely fake. Do not open.',
        backdrop: 'radial-gradient(circle at 50% 50%, #3b2a70, #0d0a1f)',
        art: <SingularityArt />,
    },
];

function WatchArt() {
    return (
        <svg viewBox="0 0 120 120" width="110" height="110" aria-hidden="true">
            <rect x="46" y="4" width="28" height="30" rx="6" fill="#8a6d2f" />
            <rect x="46" y="86" width="28" height="30" rx="6" fill="#8a6d2f" />
            <circle cx="60" cy="60" r="34" fill="#d4a84a" />
            <circle cx="60" cy="60" r="28" fill="#0f3d2e" />
            {Array.from({ length: 12 }, (_, i) => (
                <rect key={i} x="59" y="35" width="2" height="5" fill="#f5e6b8"
                    transform={`rotate(${i * 30} 60 60)`} />
            ))}
            <line x1="60" y1="60" x2="60" y2="42" stroke="#f5e6b8" strokeWidth="3" strokeLinecap="round" />
            <line x1="60" y1="60" x2="73" y2="66" stroke="#f5e6b8" strokeWidth="2" strokeLinecap="round" />
            <circle cx="60" cy="60" r="2.5" fill="#d4a84a" />
            <rect x="93" y="56" width="6" height="8" rx="2" fill="#b88d35" />
        </svg>
    );
}

const CAR_BODY = 'M12 62 C14 50 30 46 46 44 L62 30 C70 25 96 24 108 30 L126 44 '
    + 'C140 46 150 52 150 62 L150 68 L12 68 Z';

function CarArt() {
    return (
        <svg viewBox="0 0 160 90" width="150" height="85" aria-hidden="true">
            <ellipse cx="80" cy="78" rx="68" ry="5" fill="rgba(0, 0, 0, 0.15)" />
            <path fill="#d7261e" d={CAR_BODY} />
            <path d="M66 33 C74 29 94 28 104 33 L116 44 L56 44 Z" fill="#2b3a4a" />
            <line x1="86" y1="30" x2="86" y2="44" stroke="#d7261e" strokeWidth="3" />
            <rect x="136" y="54" width="10" height="4" rx="2" fill="#ffe08a" />
            <rect x="14" y="56" width="8" height="4" rx="2" fill="#ff7b6e" />
            <circle cx="44" cy="68" r="12" fill="#1d1d1f" />
            <circle cx="44" cy="68" r="5" fill="#c9c9cf" />
            <circle cx="120" cy="68" r="12" fill="#1d1d1f" />
            <circle cx="120" cy="68" r="5" fill="#c9c9cf" />
            <text x="80" y="60" textAnchor="middle" fontSize="9" fontWeight="700" fill="#ffe08a">FAKE</text>
        </svg>
    );
}

function SingularityArt() {
    return (
        <svg viewBox="0 0 120 120" width="110" height="110" aria-hidden="true">
            <defs>
                <radialGradient id="fake-co-disk">
                    <stop offset="0.45" stopColor="#ffb347" stopOpacity="0" />
                    <stop offset="0.6" stopColor="#ffd27a" />
                    <stop offset="0.8" stopColor="#ff5e8a" />
                    <stop offset="1" stopColor="#7b3fe4" stopOpacity="0" />
                </radialGradient>
            </defs>
            {[[20, 22], [98, 16], [104, 92], [14, 100], [70, 8]].map(([cx, cy]) => (
                <circle key={cx} cx={cx} cy={cy} r="1.3" fill="#fff" />
            ))}
            <ellipse cx="60" cy="60" rx="52" ry="18" fill="url(#fake-co-disk)" transform="rotate(-14 60 60)" />
            <circle cx="60" cy="60" r="17" fill="#000" stroke="#ffcf7a" strokeWidth="1.5" />
            <path d="M14 66 C40 80 84 76 108 52" fill="none" stroke="#ffd27a" strokeWidth="2.5" opacity="0.8" />
        </svg>
    );
}

/* Toggle Icon Navbar */
let menuIcon = document.querySelector('.hamburger');
let navbar = document.querySelector('.nav-links');

menuIcon.onclick = () => {
    menuIcon.classList.toggle('bx-x');
    navbar.classList.toggle('active');
};

/* Scroll Sections Active Link */
let sections = document.querySelectorAll('section');
let navLinks = document.querySelectorAll('.navbar .nav-links a');

window.onscroll = () => {
    sections.forEach(sec => {
        let top = window.scrollY;
        let offset = sec.offsetTop - 150;
        let height = sec.offsetHeight;
        let id = sec.getAttribute('id');

        if (top >= offset && top < offset + height) {
            navLinks.forEach(links => {
                links.classList.remove('active');
                document.querySelector('.navbar .nav-links a[href*=' + id + ']').classList.add('active');
            });
        };
    });

    /* Sticky Navbar */
    let header = document.querySelector('.navbar');
    if (header) {
        header.classList.toggle('sticky', window.scrollY > 100);
    }

    /* Remove toggle icon and navbar when click navbar link (scroll) */
    menuIcon.classList.remove('bx-x');
    navbar.classList.remove('active');
};

/* Scroll Reveal */
if (typeof ScrollReveal !== 'undefined') {
    ScrollReveal({
        // reset: true,
        distance: '80px',
        duration: 2000,
        delay: 200
    });

    ScrollReveal().reveal('.hero-content, .heading', { origin: 'top' });
    ScrollReveal().reveal('.hero-img, .projects-container, .skills-container, .contact form', { origin: 'bottom' });
    ScrollReveal().reveal('.hero-content h1, .about-img', { origin: 'left' });
    ScrollReveal().reveal('.hero-content p, .about-content', { origin: 'right' });
}

/* Typed JS */
/* Typed JS */
if (typeof Typed !== 'undefined') {
    const typed = new Typed('.multiple-text', {
        strings: ['Java Developer', 'Python Developer', 'Web Developer', 'AI Enthusiast'],
        typeSpeed: 100,
        backSpeed: 100,
        backDelay: 1000,
        loop: true
    });
}

/* Contact Form Handling */
const contactForm = document.getElementById('contactForm');

if (contactForm) {
    contactForm.addEventListener('submit', function (e) {
        e.preventDefault();

        const fullName = contactForm.querySelector('input[name="fullName"]').value;
        const email = contactForm.querySelector('input[name="email"]').value;
        const mobileNumber = contactForm.querySelector('input[name="mobileNumber"]').value;
        const emailSubject = contactForm.querySelector('input[name="emailSubject"]').value;
        const message = contactForm.querySelector('textarea[name="message"]').value;

        const bodyMessage = `Name: ${fullName}%0AEmail: ${email}%0AMobile: ${mobileNumber}%0A%0A${message}`;

        // Construct mailto link
        const mailtoLink = `mailto:shanthinimca.tech@gmail.com?subject=${encodeURIComponent(emailSubject)}&body=${bodyMessage}`;

        // Open email client
        window.location.href = mailtoLink;

        // Optional: Show a message or reset form
        // alert("Redirecting to your email client...");
        contactForm.reset();
    });
}

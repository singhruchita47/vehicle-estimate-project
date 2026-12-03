/**
 * AutoValuate AI - Vehicle Price Estimation and Market Insights
 * Global Application JavaScript
 */

document.addEventListener('DOMContentLoaded', () => {
    // Enable Bootstrap tooltips if any
    const tooltipTriggerList = [].slice.call(document.querySelectorAll('[data-bs-toggle="tooltip"]'));
    tooltipTriggerList.map(function (tooltipTriggerEl) {
        return new bootstrap.Tooltip(tooltipTriggerEl);
    });

    console.log("AutoValuate AI application initialized successfully.");
});
